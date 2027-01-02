"""
The speaker's text agent: Grok Build (xAI's agent for the terminal) at work beside the voice model.

The voice model of a live conversation (src/live.py) talks; this agent does: it searches and reads the web,
computes, writes and runs programs, keeps files — on the speaker itself. The two work in tandem: the voice model
hands the agent a task in words, goes on talking, and gets the answer back as text.

Grok runs as `grok agent stdio` for the length of a call and is spoken to in ACP (https://agentclientprotocol.com):
JSON-RPC, one message per line, on its stdin and stdout. A call opens a Grok session (`session/new`) or goes on with
the one of the conversation's earlier calls (`session/resume`): Grok keeps every session on disk, under ~/.grok. A
task is one `session/prompt`; its answer is the last stretch of text Grok says, after its last step. One task runs at
a time, the next ones wait in a queue here. `steer()` interrupts the running task (`session/cancel`) and gives Grok a
correction in the same session, so it goes on with what it knows; `stop()` interrupts it and drops the queue.

Grok works in one folder, ~/raspidr-data by default: the archive of the speaker's conversations (`sessions/`,
src/sessions.py) is there for it to read, and `agent/` is for what it makes itself. What it is and what it is for
is written in AGENTS.md in that folder — the file Grok reads by itself at the start of every session. It is made
from ABOUT below when it is missing and is the owner's to edit from then on. Grok reads it only in a folder it
trusts, so the folder is trusted once (`grok --trust`).

Grok is started with every tool approved (nobody is there to press "allow") and confined by bubblewrap, since the
kernel of Raspberry Pi OS has no Landlock and Grok's own sandbox refuses to start without it:

    home    (default) the system is read-only, the home folder is writable, /tmp and /run are the agent's own and
            empty; no sudo (no new privileges), no other processes in sight, no sound card, no GPIO
    folder  as home, but only the agent's folder (the archive included) and ~/.grok are writable
    off     no confinement: Grok is the user, and on the speaker the user has sudo without a password

In both confined modes what gives access to other things is hidden: ~/.ssh, ~/.gnupg, the project's .env (the API
keys) and the speaker's sign-in to xAI. In every mode Grok's environment is the assistant's without the speaker's
settings and keys and without the owner's ssh agent. The network stays open: Grok needs it.

    python src/agent.py "Сколько будет 17 * 23?"       a task: its steps as they go by, then the answer
    python src/agent.py --resume <session id> "..."    in an earlier session

Settings (.env), all optional: RASPIDR_AGENT_BIN (~/.grok/bin/grok, else `grok` on PATH), RASPIDR_AGENT_DIR (the
agent's folder, ~/raspidr-data), RASPIDR_AGENT_MODEL and RASPIDR_AGENT_EFFORT (Grok's own defaults),
RASPIDR_AGENT_SANDBOX (home | folder | off) and RASPIDR_AGENT_APPROVE (all | none: with none every tool that asks
for approval is refused, so the agent only reads).
"""
import argparse
import collections
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time

from xai_auth import env, store_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
OPEN_WAIT = 30.0  # s Grok has for every step of opening its session
TASK_LIMIT = 600.0  # s a task may take before it is interrupted
CANCEL_WAIT = 10.0  # s Grok has to end a task it was told to interrupt, before it is stopped itself
SANDBOXES = ("home", "folder", "off")
FOLDER = "~/raspidr-data"
ABOUT_FILE = "AGENTS.md"  # what Grok reads by itself in its folder
ABOUT = """\
# Ирис: агент колонки

Ты — агент умной колонки по имени Ирис. Колонка — это Raspberry Pi Zero 2 W с микрофоном, динамиками, камерой и
батареей. Она стоит дома у владельца и разговаривает с ним голосом.

## Кто ты и зачем

У колонки две половины, они работают в паре:

- **голосовая модель** разговаривает: слышит человека и сразу отвечает ему вслух, коротко;
- **ты** делаешь всё, что не сделать одним ответом: помнишь и находишь, о чём говорили раньше, ведёшь файлы
  и заметки, смотришь, что происходит на самой колонке, пользуешься инструментами и другими агентами, которые к
  тебе подключены. Их становится больше, и дела бывают большими: что тебе доступно сейчас, смотри по своим
  инструментам, а не по этому списку. Искать в
  интернете голосовая модель умеет и сама, тебе такое передают редко.

Задачи тебе передаёт голосовая модель — со слов человека, который говорит с колонкой. Ты его не слышишь, и он
тебя не слышит: твой ответ голосовая модель перескажет вслух. Для человека вы одна Ирис, поэтому о себе говори
в женском роде.

## Как отвечать

- Коротко и по делу, одной-тремя фразами: это будет сказано голосом.
- Обычным текстом: без разметки, списков, таблиц, кода и ссылок. Числа и названия пиши так, как их удобно
  произнести.
- На языке задачи, обычно это русский.
- Подробности, которые не уместить в пару фраз, сохрани в файл в папке `agent/` и скажи, как он называется.
- Переспросить нельзя. Если без уточнения никак — скажи в ответе, чего именно не хватает.
- Не выдумывай: если не получилось или ты не знаешь — так и скажи.
- Тебя могут прервать и прислать поправку: продолжай ту же задачу с её учётом.

## Где ты работаешь

Твоя рабочая папка — эта:

- `{sessions}` — архив разговоров колонки, по папке на разговор: `ГГГГ-ММ/ГГГГ-ММ-ДД_чч-мм-сс/`. В каждой лежат
  `transcript.md` (разговор для чтения), `events.jsonl` (он же по событиям) и `session.json` (карточка);
  `current.json` рядом с месяцами — разговор, который идёт сейчас. Здесь ищи, о чём говорили раньше. Архив ведёт
  сама колонка: читай его, но не меняй и не удаляй.
- `logs/` — журналы колонки: записи отладочных запусков, новых строк в них не появляется, и обычно журнал
  батареи.
- {battery}
- `agent/` — твоя папка: всё, что создаёшь сама, клади сюда.
- `AGENTS.md` — этот файл.

Что колонка делает прямо сейчас, пишется не в файл, а в системный журнал. Читай его так:
`journalctl -u raspidr-assistant --since "-10min" --no-pager -o cat` — разговоры, вызовы инструментов,
ошибки; `-u raspidr-knob` — ручка, кольцо и батарея. Других журналов у колонки нет: не ищи их в других
местах.

Что ещё есть на колонке:

- `~/raspidr/` — её программа; как всё устроено, написано в `~/raspidr/docs/`.

## Ограничения

- Ты в песочнице: система доступна только на чтение, `sudo` не работает, звуковая карта, кольцо, ручка и камера
  тебе недоступны, ключи и пароли скрыты. Не пытайся это обойти — скажи, что так нельзя.
- Памяти 416 МБ, процессор слабый, питание от батареи: не запускай тяжёлых и долгих процессов и не ставь
  больших пакетов.
- Программу колонки в `~/raspidr/` не меняй, пока об этом прямо не попросили.
"""
BATTERY = ("Журнал батареи — `{path}`, строка в минуту: время, заряд в процентах, напряжение, стоит ли на зарядке\n"
           "  (1 — да), загрузка процессора. Строка со `start` значит, что служба запустилась заново; файл с `.1` на\n"
           "  конце — его прежняя часть.")
EARLY = "Поправка к этой задаче, пришедшая раньше, чем ты за неё взялась: {text}"
NO_BATTERY = "Журнал батареи на этой колонке не ведётся."
STEER = ("Поправка к задаче, которую ты сейчас выполнял и которую я прервала: {text}\n"
         "Продолжай ту же задачу с учётом поправки.")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def one_line(text, limit=None):
    text = " ".join(str(text).split())
    return text if not limit or len(text) <= limit else text[:limit] + " …"


class AgentError(RuntimeError):
    pass


def confinement(mode, folder, home=None):
    """The command Grok is started under for the sandbox `mode`: bubblewrap and its arguments, [] for off."""
    if mode == "off":
        return []
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise AgentError("bubblewrap is not installed (sudo apt install bubblewrap): the agent is not started "
                         "unconfined; RASPIDR_AGENT_SANDBOX=off says it may be")
    home = pathlib.Path(home or pathlib.Path.home())
    cmd = [bwrap, "--die-with-parent", "--unshare-pid", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/tmp", "--tmpfs", "/run"]
    for path in ([home] if mode == "home" else [pathlib.Path(folder), home / ".grok"]):
        cmd += ["--bind", str(path), str(path)]
    # hidden after the binds: what is mounted later covers what was mounted before
    for path in (home / ".ssh", home / ".gnupg", ROOT / ".env", store_file()):  # store_file(): the sign-in to xAI
        if path.is_dir():
            cmd += ["--tmpfs", str(path)]
        elif path.exists():
            cmd += ["--ro-bind", "/dev/null", str(path)]
    return cmd + ["--chdir", str(folder)]


# What of the assistant's own environment Grok is not to get: the speaker's settings and keys (a unit override or
# a shell may export what .env otherwise holds) and the owner's ssh agent. Grok's own variables stay.
NOT_FOR_GROK = re.compile(r"^(SSH_AUTH_SOCK$|RASPIDR_|XAI_|GROQ_|HERMES_)|(_KEY|_TOKEN|_SECRET|_PASSWORD)$")


def environment():
    """The environment Grok is started with."""
    return {k: v for k, v in os.environ.items() if k.startswith("GROK_") or not NOT_FOR_GROK.search(k)}


def giving_way():
    """The command that makes Grok give way to the conversation's sound: the lowest CPU priority and the idle
    disk class. Its start reads a 200 MB program from the card while the audio loop of the call is running."""
    return ((["nice", "-n", "19"] if shutil.which("nice") else [])
            + (["ionice", "-c", "3"] if shutil.which("ionice") else []))


class Task:
    """What the agent was asked and what came of it. `done` is set when it is over, whatever the outcome."""

    def __init__(self, n, text, kind="task", label=None):
        self.n, self.text, self.kind = n, text, kind
        self.label = label or text  # the task as the voice model put it: `text` may wrap it for Grok
        self.state = "queued"  # queued | running | done | cancelled | failed
        self.asked = time.monotonic()
        self.started = self.ended = None
        self.parts = [""]  # what the agent said, a part per stretch between two steps: the last one is the answer
        self.steps = []  # the titles of its tool calls, in order
        self.step_ids = {}  # tool call id → its place in steps
        self.why = ""  # why it failed, or how it stopped when not at the end of its turn
        self.done = threading.Event()
        self.unanswered = None  # the timer that stops Grok when it does not end this task after an interruption
        self.reported = False  # live.py: its outcome went back as the answer of the tool call that started it
        self.late = False  # live.py: that tool call answered "working": the outcome goes to the conversation later

    @property
    def answer(self):
        return next((part.strip() for part in reversed(self.parts) if part.strip()), "")

    def took(self):
        start = self.started or self.asked
        return (self.ended or time.monotonic()) - start

    def report(self):
        """The task for the voice model."""
        if self.state == "done":
            return {"status": "done", "answer": self.answer or "(the agent finished without a word)",
                    "took_s": round(self.took()), **({"note": self.why} if self.why else {})}
        if self.state == "failed":
            return {"status": "failed", "error": self.why or "unknown"}
        if self.state == "running":
            return {"status": "working", "task": one_line(self.label, 200), "for_s": round(self.took()),
                    "steps": len(self.steps), **({"step": one_line(self.steps[-1], 120)} if self.steps else {})}
        return {"status": self.state}


class Agent:
    """Grok for one call. `on_done(task)` is called, from a thread of the agent's, when a task is over."""

    def __init__(self, folder=None, binary=None, model=None, effort=None, sandbox="home", approve=True,
                 on_done=None, on_step=None, log=log):
        self.folder = pathlib.Path(folder or FOLDER).expanduser()
        self.binary = self.find(binary)
        self.model, self.effort = model or None, effort or None
        self.sandbox = sandbox if sandbox in SANDBOXES else "home"
        self.approve = approve
        self.on_done, self.on_step, self.log = on_done, on_step, log
        self.lock = threading.RLock()  # the tasks, the session and the answers awaited
        self.writing = threading.Lock()  # Grok's stdin
        self.starting = threading.Lock()  # one start at a time; the tasks' lock is not held meanwhile
        self.proc = None
        self.session = None  # Grok's session id once it is open
        self.resumed = False
        self.closed = False
        self.gone = ""  # why Grok is not running any more
        self.errors = collections.deque(maxlen=5)  # the last lines of Grok's stderr
        self.pending = {}  # request id → {"event", "answer", "then"}
        self.ids = 0
        self.tasks = 0
        self.queue = collections.deque()
        self.current = None
        self.last = None  # the task that ended last

    @classmethod
    def from_env(cls, **settings):
        """The settings of .env (see .env.example)."""
        return cls(**{"folder": env("RASPIDR_AGENT_DIR", "").strip() or None,
                      "binary": env("RASPIDR_AGENT_BIN", "").strip() or None,
                      "model": env("RASPIDR_AGENT_MODEL", "").strip() or None,
                      "effort": env("RASPIDR_AGENT_EFFORT", "").strip() or None,
                      "sandbox": env("RASPIDR_AGENT_SANDBOX", "home").strip().lower() or "home",
                      "approve": env("RASPIDR_AGENT_APPROVE", "all").strip().lower() != "none", **settings})

    @staticmethod
    def find(binary=None):
        """Grok's program: the one named, else ~/.grok/bin/grok (where its installer puts it), else on PATH."""
        if binary:
            path = pathlib.Path(binary).expanduser()
            return str(path) if path.exists() else shutil.which(binary)
        home = pathlib.Path("~/.grok/bin/grok").expanduser()
        return str(home) if home.exists() else shutil.which("grok")

    def available(self):
        return bool(self.binary)

    # ------------------------------------------------------------ the process

    def start(self):
        """Starts Grok (once). Raises AgentError when it cannot be started.

        The tasks' lock is held only to look at the state and to take the process in: preparing the folder can
        wait a minute for Grok to trust it, and busy(), ask() and status() are called from the loop that carries
        the call's sound."""
        with self.starting:
            with self.lock:
                if self.proc is not None:
                    return
                if self.closed:
                    raise AgentError("the agent is closed")
            if not self.binary:
                raise AgentError("Grok is not installed (https://x.ai/cli/install.sh)")
            cmd = giving_way() + confinement(self.sandbox, self.folder) + [self.binary, "agent"]
            self._prepare()
            cmd += ["--always-approve"] if self.approve else []
            cmd += ["--model", self.model] if self.model else []
            cmd += ["--reasoning-effort", self.effort] if self.effort else []
            try:
                proc = subprocess.Popen(cmd + ["stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=str(self.folder), env=environment())
            except OSError as e:
                raise AgentError(f"Grok did not start: {e}") from e
            with self.lock:
                closed = self.closed
                if not closed:
                    self.proc = proc
            if closed:  # closed while it was starting: nobody is left to stop it later
                proc.kill()
                proc.wait()
                raise AgentError("the agent is closed")
            threading.Thread(target=self._read, args=(proc,), daemon=True).start()
            threading.Thread(target=self._drain, args=(proc,), daemon=True).start()

    def _prepare(self):
        """The agent's folder as Grok is to find it: with AGENTS.md, which says what the agent is, and trusted,
        so that Grok reads it. Neither is done twice: the file is the owner's once it exists."""
        own = self.folder / "agent"
        try:
            own.mkdir(parents=True, exist_ok=True)
            about = self.folder / ABOUT_FILE
            if not about.exists():
                sessions = env("RASPIDR_SESSIONS_DIR", "").strip() or f"{FOLDER}/sessions"
                power = env("RASPIDR_POWER_LOG", "").strip() or f"{FOLDER}/logs/power.csv"  # as the knob reads it
                battery = NO_BATTERY if power.lower() in ("off", "0", "no", "false") \
                    else BATTERY.format(path=self._shown(power))
                about.write_text(ABOUT.replace("{sessions}", self._shown(sessions) + "/")
                                 .replace("{battery}", battery), encoding="utf-8")
                self.log(f"[AGENT] wrote {about}: what the agent is and what it is for")
        except OSError as e:
            raise AgentError(f"the agent's folder {self.folder} cannot be prepared: {e}") from e
        if self._trusted():
            return
        try:  # the documented way to trust a folder without Grok's screen
            subprocess.run([self.binary, "--trust", "inspect"], cwd=str(self.folder), stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.log(f"[AGENT] Grok was not told to trust {self.folder}: {e!r}")
        self.log(f"[AGENT] Grok {'now trusts' if self._trusted() else 'does not trust'} {self.folder}"
                 f"{'' if self._trusted() else f': it will not read {ABOUT_FILE} there'}")

    def _shown(self, path):
        """A path as AGENTS.md names it: from the agent's folder when it is inside, else from the home folder."""
        full = pathlib.Path(path).expanduser()
        for base, prefix in ((self.folder, ""), (pathlib.Path.home(), "~/")):
            try:
                return prefix + str(full.relative_to(base))
            except ValueError:
                pass
        return str(full)

    def _trusted(self):
        """Whether Grok trusts the agent's folder: only then does it read AGENTS.md there."""
        home = pathlib.Path(os.environ.get("GROK_HOME") or "~/.grok").expanduser()
        try:
            import tomllib
            with open(home / "trusted_folders.toml", "rb") as f:
                folders = tomllib.load(f).get("folders") or {}
        except (ImportError, OSError, ValueError):
            return False
        return (folders.get(str(self.folder.resolve())) or {}).get("trusted") is True

    def open(self, resume=None):
        """Opens Grok's session: the one with the id `resume`, else (or when Grok no longer has it) a new one.
        Blocks for a second or two. Returns (the session's id, whether it is the earlier one)."""
        t0 = time.monotonic()
        self.start()
        self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                     "clientInfo": {"name": "raspidr", "version": "1"}})
        base = {"cwd": str(self.folder), "mcpServers": []}
        mode = {"yoloMode": True} if self.approve else {}
        session = None
        if resume:
            try:
                self._request("session/resume", {**base, "sessionId": resume, "_meta": mode})
                session = resume
            except AgentError as e:
                self.log(f"[AGENT] Grok does not go on with the session {resume}: {e}; a new one")
        resumed = session is not None
        if not session:
            session = self._request("session/new", {**base, "_meta": mode}).get("sessionId")
            if not session:
                raise AgentError("Grok opened no session")
        with self.lock:
            self.session, self.resumed = session, resumed
            self._next()
        self.log(f"[AGENT] Grok is ready in {time.monotonic() - t0:.1f} s: "
                 f"{'the earlier' if resumed else 'a new'} session {session}, sandbox {self.sandbox}"
                 + ("" if self.approve else ", nothing that asks for approval is allowed"))
        return session, resumed

    def close(self, why=None):
        """Stops Grok for good: the running task is interrupted, the session stays on disk. With `why` — the
        agent is given up in the middle of a call — the tasks that were waiting fail for that reason and are
        reported through on_done like any task that is over; at the end of a call nobody is left to tell."""
        with self.lock:
            self.closed = True
            proc, running = self.proc, self.current
            waiting = list(self.queue)
            self.queue.clear()
        for task in waiting:  # nothing waits for a task that will never start
            task.state, task.why, task.ended = "failed", why or "the agent is closed", time.monotonic()
            task.done.set()
            if why and self.on_done:
                self.on_done(task)
        if proc is None or proc.poll() is not None:
            return
        if running and self.session:
            self._send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": self.session}})
        try:
            proc.stdin.close()  # Grok saves the session and leaves
        except OSError:
            pass
        for stop in (proc.terminate, proc.kill):
            try:
                proc.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                stop()
        proc.wait()

    # ------------------------------------------------------------ tasks

    def ask(self, text, kind="task", first=False, label=None):
        """Gives the agent a task: it runs at once or waits for the ones before it. Returns the Task."""
        with self.lock:
            self.tasks += 1
            task = Task(self.tasks, str(text).strip(), kind, label)
            if self.closed or self.gone:
                task.state, task.why = "failed", self.gone or "the agent is closed"
                task.done.set()
                return task
            (self.queue.appendleft if first else self.queue.append)(task)
            self._next()
            return task

    def steer(self, text):
        """A correction to the task under way: that one is interrupted and the agent goes on, in the same session,
        with the correction. A task that has not started yet (Grok's session is still opening) takes the
        correction in and is returned itself. With no task at all it is a task like any other."""
        text = str(text).strip()
        with self.lock:
            running = self.current
            if not running and self.queue and not (self.closed or self.gone):
                task = self.queue[-1]  # the one the voice model has just given
                task.text += "\n\n" + EARLY.format(text=text)
                task.label += f" (с поправкой: {text})"
                self.log(f"[AGENT] task {task.n} takes a correction before it starts: {one_line(text, 200)}")
                return task
            if not running:
                return self.ask(text, "steer")
            task = self.ask(STEER.format(text=text), "steer", first=True, label=text)
            self._cancel()
            return task

    def stop(self):
        """Interrupts the task under way and drops the ones that wait. What was stopped, for the voice model."""
        with self.lock:
            running, waiting = self.current, list(self.queue)
            self.queue.clear()
            for task in waiting:
                task.state, task.ended = "cancelled", time.monotonic()
                task.done.set()
            if running:
                self._cancel()
            return {"stopped": bool(running), **({"task": one_line(running.label, 200)} if running else {}),
                    **({"dropped_from_queue": len(waiting)} if waiting else {})}

    def busy(self):
        with self.lock:
            return bool(self.current or self.queue) and not self.gone

    def status(self):
        """What the agent is doing, for the voice model."""
        with self.lock:
            if self.gone or self.closed:
                return {"state": "not running", **({"error": self.gone} if self.gone else {})}
            running = self.current
            state = {"state": "working" if running else "idle" if self.session else "starting"}
            if running:
                state.update(running.report())
                state.pop("status", None)
                said = one_line(" ".join(running.parts), 300)
                if said:
                    state["said_so_far"] = said
            if self.queue:
                state["queued"] = len(self.queue)
            if self.last:
                state["last_task"] = {"task": one_line(self.last.label, 200), **self.last.report()}
            return state

    # ------------------------------------------------------------ inside

    def _send(self, message):
        proc = self.proc
        try:
            with self.writing:
                proc.stdin.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
                proc.stdin.flush()
            return True
        except (OSError, ValueError, AttributeError):  # Grok is gone, or never started
            return False

    def _request(self, method, params, timeout=OPEN_WAIT, then=None):
        """A request to Grok. With `then` it returns at once and `then(answer)` is called in the reader's thread;
        without, it waits and returns the result or raises AgentError."""
        with self.lock:
            if self.gone:
                raise AgentError(self.gone)
            self.ids += 1
            rid = self.ids
            slot = self.pending[rid] = {"event": threading.Event(), "answer": None, "then": then}
        if not self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}):
            with self.lock:
                self.pending.pop(rid, None)
            raise AgentError(self.gone or "Grok is not running")
        if then:
            return rid
        if not slot["event"].wait(timeout):
            with self.lock:
                self.pending.pop(rid, None)
            raise AgentError(f"Grok did not answer {method} within {timeout:g} s")
        answer = slot["answer"]
        if "error" in answer:
            raise AgentError(one_line((answer["error"] or {}).get("message") or answer["error"], 300))
        return answer.get("result") or {}

    def _cancel(self):
        """Tells Grok to interrupt the task under way (the lock is held). ACP has it answer the task's prompt as
        cancelled; a Grok that does not is stopped after CANCEL_WAIT, or the task would hold the queue, and the
        call, for good."""
        self._send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": self.session}})
        task = self.current
        if task and not task.unanswered:
            task.unanswered = threading.Timer(CANCEL_WAIT, self._unanswered, [task])
            task.unanswered.daemon = True
            task.unanswered.start()

    def _unanswered(self, task):
        with self.lock:
            if self.current is not task or task.done.is_set():
                return
            proc = self.proc
            task.why = (task.why + "; " if task.why else "") + "it did not stop when interrupted, so Grok was stopped"
        self.log(f"[AGENT] Grok has not ended task {task.n} {CANCEL_WAIT:g} s after it was interrupted: stopping Grok")
        if proc is not None and proc.poll() is None:
            proc.kill()  # _left() fails the task and whatever waits behind it

    def _next(self):
        """Starts the first task that waits when nothing runs (the lock is held)."""
        if self.current or not self.session or not self.queue or self.gone or self.closed:
            return
        task = self.current = self.queue.popleft()
        task.state, task.started = "running", time.monotonic()
        self.log(f"[AGENT] task {task.n}" + (" (a correction)" if task.kind == "steer" else "")
                 + f": {one_line(task.label, 200)}")
        timer = threading.Timer(TASK_LIMIT, self._overdue, [task])
        timer.daemon = True
        timer.start()
        try:
            self._request("session/prompt", {"sessionId": self.session,
                                             "prompt": [{"type": "text", "text": task.text}]},
                          then=lambda answer: self._answered(task, answer, timer))
        except AgentError as e:
            self._answered(task, {"error": {"message": str(e)}}, timer)

    def _overdue(self, task):
        with self.lock:
            if self.current is task:
                task.why = f"interrupted after {TASK_LIMIT:g} s"
                self.log(f"[AGENT] task {task.n} is taking more than {TASK_LIMIT:g} s: interrupting it")
                self._cancel()

    def _answered(self, task, answer, timer=None):
        """The task's prompt is over: its outcome, then the next task."""
        for timer in (timer, task.unanswered):
            if timer:
                timer.cancel()
        with self.lock:
            if task.done.is_set():
                return
            task.ended = time.monotonic()
            if "error" in answer:
                task.state = "failed"
                task.why = task.why or one_line((answer["error"] or {}).get("message") or answer["error"], 300)
            else:
                reason = (answer.get("result") or {}).get("stopReason") or "end_turn"
                if reason == "cancelled" and not task.why:
                    task.state = "cancelled"
                elif reason == "cancelled":  # interrupted for taking too long: what it said so far is the answer
                    task.state = "done"
                else:
                    task.state, task.why = "done", "" if reason == "end_turn" else f"stopped: {reason}"
            if self.current is task:
                self.current = None
            self.last = task
            self._next()
        self.log(f"[AGENT] task {task.n} {task.state} in {task.took():.1f} s, {len(task.steps)} steps"
                 + (f": {one_line(task.answer, 300)}" if task.state == "done" else f": {task.why}" if task.why else ""))
        task.done.set()
        if self.on_done and not self.closed:
            self.on_done(task)

    def _read(self, proc):
        for raw in proc.stdout:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if "method" in msg and "id" in msg:
                self._asked(msg)
            elif "method" in msg:
                self._told(msg)
            elif "id" in msg:
                with self.lock:
                    slot = self.pending.pop(msg["id"], None)
                if slot:
                    slot["answer"] = msg
                    slot["event"].set()
                    if slot["then"]:
                        slot["then"](msg)
        self._left(proc)

    def _left(self, proc):
        """Grok's stdout ended: it is gone. Whatever waits for it fails."""
        code = proc.wait()
        with self.lock:
            last = " | ".join(self.errors)
            self.gone = f"Grok stopped (exit code {code})" + (f": {one_line(last, 300)}" if last else "")
            slots, self.pending = list(self.pending.values()), {}
            waiting = list(self.queue)
            self.queue.clear()
        if not self.closed:
            self.log(f"[AGENT] {self.gone}")
        failure = {"error": {"message": self.gone}}
        for slot in slots:
            slot["answer"] = failure
            slot["event"].set()
            if slot["then"]:
                slot["then"](failure)
        for task in waiting:
            self._answered(task, failure)

    def _drain(self, proc):
        """Reads what Grok says on stderr, so that its pipe never fills; the last lines explain a failure."""
        for raw in proc.stderr:
            line = raw.decode(errors="replace").strip()
            if line:
                self.errors.append(line)
                if line.lower().startswith(("error", "warning")):
                    self.log(f"[AGENT] Grok: {one_line(line, 300)}")

    def _asked(self, msg):
        """A request of Grok's. The only one answered is for a permission, by the setting; the files and the
        terminals of an ACP client are not offered, so Grok uses its own."""
        if msg["method"] != "session/request_permission":
            return self._send({"jsonrpc": "2.0", "id": msg["id"],
                               "error": {"code": -32601, "message": "not supported by this client"}})
        params = msg.get("params") or {}
        options = [o for o in params.get("options") or [] if isinstance(o, dict)]
        wanted = "allow" if self.approve else "reject"
        pick = next((o for o in options if o.get("kind") == f"{wanted}_once"), None) \
            or next((o for o in options if str(o.get("kind", "")).startswith(wanted)), None)
        title = one_line((params.get("toolCall") or {}).get("title") or "", 160)
        self.log(f"[AGENT] Grok asks for a permission ({title}): "
                 + (f"{pick.get('optionId')}" if pick else "no such option, cancelled"))
        outcome = {"outcome": "selected", "optionId": pick["optionId"]} if pick else {"outcome": "cancelled"}
        self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": outcome}})

    def _told(self, msg):
        """A notification of Grok's: the text and the steps of the task under way."""
        if msg["method"] != "session/update":
            return
        update = (msg.get("params") or {}).get("update") or {}
        kind = update.get("sessionUpdate")
        step = None
        with self.lock:
            task = self.current
            if not task:
                return
            if kind == "agent_message_chunk":
                task.parts[-1] += str((update.get("content") or {}).get("text") or "")
            elif kind in ("tool_call", "tool_call_update") and update.get("toolCallId"):
                call, title = update["toolCallId"], one_line(update.get("title") or "", 200)
                if call not in task.step_ids:
                    task.step_ids[call] = len(task.steps)
                    task.steps.append(title or "a tool call")
                    if task.parts[-1].strip():
                        task.parts.append("")  # what is said after a step is a new stretch
                elif title and kind == "tool_call_update":
                    task.steps[task.step_ids[call]] = title  # the update names the step in full
                    step = title
        if step and self.on_step:
            self.on_step(task, step)


def main():
    p = argparse.ArgumentParser(description="The speaker's text agent (Grok Build): tasks from the command line.")
    p.add_argument("tasks", nargs="+", help="what to ask the agent, one after another in one session")
    p.add_argument("--resume", help="the id of an earlier session to go on with")
    p.add_argument("--sandbox", choices=SANDBOXES, help="in place of RASPIDR_AGENT_SANDBOX")
    args = p.parse_args()
    settings = {"sandbox": args.sandbox} if args.sandbox else {}
    agent = Agent.from_env(on_step=lambda task, step: log(f"[AGENT]   step: {one_line(step, 160)}"), **settings)
    try:
        agent.open(args.resume)
        for text in args.tasks:
            task = agent.ask(text)
            task.done.wait()
            print(f"\n    agent: {json.dumps(task.report(), ensure_ascii=False)}\n", flush=True)
    except AgentError as e:
        log(f"[AGENT] {e}")
        return 1
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
