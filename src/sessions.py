#!/usr/bin/env python3
"""Sessions of the live mode and their archive on the SD card.

A *call* is one connection to xAI's voice model: from the wake word to the hang-up. A *session* is one conversation
as the owner sees it: one call or several with less than the timeout between them. A session has one xAI
conversation id, so the model remembers the earlier calls (xAI's session resumption), and one folder of the archive:

    <archive>/current.json                    the session that is open, to outlive a restart or a reboot
    <archive>/2027-01/2027-01-02_00-41-07/    one session, named by the local time its first call started
        session.json                          its card: conversation id, calls, model, voice, counters, and
                                              the id of the text agent's session (src/agent.py)
        events.jsonl                          one line per event, for programs
        transcript.md                         the same for reading
        photos/00-43-12_look.jpg              the frames the `look` tool sent

There is no audio and no network here. The caller (src/live.py) asks `Sessions.call()` for a `Call`, connects with
its `resume_id`, tells it what the server answered (`connected`), then reports the turns and the tool calls. A call
in which nothing was said leaves no trace, and a new session gets its folder only with its first event: the wake
word goes off by mistake now and then.

The pause that ends a session counts from the last thing said. When the server has forgotten a conversation it does
not say so: it starts an empty one under the same id, so "nothing was replayed though something was kept" is how a
forgotten session is told, and a new one starts.

Everything is written by one thread of its own, in order, every line forced to the card: a slow card never holds
the audio up, and a power cut loses a line at most. A disk error is logged and never stops a conversation.

    python src/sessions.py            what the archive holds: the open session and the latest ones
    python src/sessions.py --clean    delete the sessions past the age limit and, when the card is full, the oldest
"""
import argparse
import datetime
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

MAX_TIMEOUT_MIN = 30.0  # xAI drops a conversation after that long without activity
WHO = {"user": "Вы:", "assistant": "Ирис:"}  # the speakers of transcript.md
# what started a call and what ended it: the words of transcript.md for the codes of events.jsonl
HOW = {"wake": "слово-активация", "button": "ручка", "triki": "Triki", "cli": "запуск вручную"}
WHY = {"goodbye": "попрощалась", "muted": "выключила микрофон", "silence": "тишина", "hangup": "отбой",
       "stopped": "остановлена", "dropped": "связь оборвалась", "error": "ошибка"}
MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября",
          "декабря")
MONTH_DIR = re.compile(r"\d{4}-\d{2}$")
SESSION_DIR = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})(-\d+)?$")
GB = 1 << 30


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def one_line(text, limit=None):
    text = " ".join(str(text).split())
    return text if not limit or len(text) <= limit else text[:limit] + " …"


def compact(value, limit=300):
    """A tool's arguments or output for the transcript: JSON on one line, cut when long."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return one_line(value, limit)
    return one_line(json.dumps(value, ensure_ascii=False), limit)


class Sessions:
    """The open session and the archive. One for the process; `call()` for every call."""

    def __init__(self, folder=None, timeout_min=MAX_TIMEOUT_MIN, keep_days=365, min_free_gb=2.0, clock=time.time,
                 free=None, log=log):
        self.folder = Path(folder).expanduser() if folder else None  # None: no archive, the session lives in memory
        self.timeout = max(0.0, min(float(timeout_min), MAX_TIMEOUT_MIN)) * 60
        self.keep_days = max(0.0, float(keep_days))
        self.min_free = max(0.0, float(min_free_gb)) * GB
        self.clock = clock
        self.free = free or self._free
        self.log = log
        self.lock = threading.RLock()
        self.current = self._load()
        self.jobs = queue.Queue()
        self.writer = None
        self.failed = None  # the last disk error, to log it once and not for every line
        self.named = set()  # the folders given out here: the writer thread makes them a moment later
        self.private = False  # the archive's own folder has been made the owner's alone

    @classmethod
    def from_env(cls, **settings):
        """The settings of .env (see .env.example). An empty RASPIDR_SESSIONS_DIR turns the archive off."""
        from xai_auth import env

        def number(name, default):
            try:
                return float(env(name, "").strip() or default)
            except ValueError:
                return default

        return cls(**{"folder": env("RASPIDR_SESSIONS_DIR", "~/raspidr-data/sessions").strip() or None,
                      "timeout_min": number("RASPIDR_SESSION_TIMEOUT_MIN", MAX_TIMEOUT_MIN),
                      "keep_days": number("RASPIDR_SESSIONS_KEEP_DAYS", 365),
                      "min_free_gb": number("RASPIDR_SESSIONS_MIN_FREE_GB", 2.0), **settings})

    # ------------------------------------------------------------ time

    def local(self, when):
        return datetime.datetime.fromtimestamp(when).astimezone()

    def stamp(self, when):
        return self.local(when).isoformat(timespec="milliseconds")

    # ------------------------------------------------------------ the open session

    def _load(self):
        if not self.folder:
            return None
        try:
            session = json.loads((self.folder / "current.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        good = (isinstance(session, dict) and isinstance(session.get("id"), str) and session["id"]
                and isinstance(session.get("last"), (int, float)) and isinstance(session.get("started"), (int, float))
                and isinstance(session.get("folder"), str) and self._is_session(session["folder"])
                and isinstance(session.get("calls"), list) and isinstance(session.get("counts"), dict))
        if not good:
            return None
        session.setdefault("kept", 0)
        return session

    @staticmethod
    def _is_session(name):
        """`name` is <month>/<session> and nothing else: the only thing this module ever writes into or deletes."""
        parts = str(name).split("/")
        return len(parts) == 2 and bool(MONTH_DIR.match(parts[0])) and bool(SESSION_DIR.match(parts[1]))

    def resumable(self, now=None):
        """The open session when the pause since the last thing said is shorter than the timeout, else None."""
        with self.lock:
            session = self.current
            if not session or not self.timeout:
                return None
            # a clock that went back (no RTC here: it does after a reboot) proves nothing: the server will tell
            return session if (self.clock() if now is None else now) - session["last"] < self.timeout else None

    def call(self, how=""):
        """A call that is starting: `how` says what started it (the wake word, the knob ...)."""
        with self.lock:
            now = self.clock()
            candidate = self.resumable(now)
            if self.current and not candidate:
                self._finish(self.current, now)
            return Call(self, how, now, candidate)

    def _finish(self, session, now):
        """The session is over: nothing resumes it any more."""
        with self.lock:
            if self.current is session:
                self.current = None
            if not session.get("folder"):
                return
            session["ended"] = session["last"]
            self._put(self._write_card, dict(session, calls=[dict(c) for c in session["calls"]],
                                             counts=dict(session["counts"])))
            self._put(self._forget, session["folder"])
            self._put(self._clean)

    def _new_folder(self, started):
        when = self.local(started)
        name = f"{when:%Y-%m}/{when:%Y-%m-%d_%H-%M-%S}"
        n, free = 1, name
        while free in self.named or (self.folder and (self.folder / free).exists()):
            n += 1
            free = f"{name}-{n}"
        self.named.add(free)
        return free

    # ------------------------------------------------------------ the writer thread

    def _put(self, job, *args):
        if not self.folder:
            return
        with self.lock:
            if not self.writer or not self.writer.is_alive():
                self.writer = threading.Thread(target=self._work, name="sessions", daemon=True)
                self.writer.start()
        self.jobs.put((job, args))

    def _work(self):
        while True:
            job, args = self.jobs.get()
            try:
                job(*args)
                self.failed = None
            except OSError as e:
                if repr(e) != self.failed:
                    self.failed = repr(e)
                    self.log(f"[SESSIONS] the archive can't be written: {e!r}")
            except Exception as e:  # noqa: BLE001 - the archive never takes a conversation down
                self.log(f"[SESSIONS] {getattr(job, '__name__', job)} failed: {e!r}")
            finally:
                self.jobs.task_done()

    def wait(self, timeout=None):
        """Returns when everything reported so far is on the card, or after `timeout` s; True when it is."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.writer and self.jobs.unfinished_tasks:
            if deadline is not None and time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    # the jobs below run in the writer thread only

    def _mkdir(self, path):
        """Makes the folder `path` of the archive. The archive holds what was said at home and what the camera saw:
        its folders and files are the owner's alone, whatever the umask."""
        if not self.private:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)  # one made earlier, or by a mkdir that lets the umask in
            self.private = True
        inside = len(path.relative_to(self.folder).parts)
        for part in reversed([path, *path.parents][:inside]):
            try:
                part.mkdir(mode=0o700)
            except FileExistsError:
                continue
            self._sync_dir(part.parent)

    @staticmethod
    def _sync_dir(path):
        """Forces the folder itself to the card: a new or a replaced file is in it only then. Without it a power
        cut right after a write could bring back the current.json of before."""
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _private(path, flags):
        return os.open(path, flags, 0o600)

    def _append(self, folder, name, text):
        path = self.folder / folder
        self._mkdir(path)
        new = not (path / name).exists()
        with open(path / name, "a", encoding="utf-8", opener=self._private) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if new:
            self._sync_dir(path)

    def _replace(self, path, data):
        self._mkdir(path.parent)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb", opener=self._private) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self._sync_dir(path.parent)

    def _write_json(self, path, value):
        self._replace(path, (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))

    def _write_current(self, session):
        self._write_json(self.folder / "current.json", session)

    def _forget(self, folder):
        """Drops current.json when it still names `folder` (a newer session may have taken its place)."""
        path = self.folder / "current.json"
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("folder") == folder:
                path.unlink()
                self._sync_dir(self.folder)
        except (OSError, ValueError, AttributeError):
            pass

    def _write_card(self, session):
        iso = lambda when: None if when is None else self.stamp(when)  # noqa: E731
        self._write_json(self.folder / session["folder"] / "session.json", {
            "folder": session["folder"], "conversation_id": session["id"], "started": iso(session["started"]),
            "last": iso(session["last"]), "ended": iso(session.get("ended")), "model": session.get("model"),
            "voice": session.get("voice"), "agent": session.get("agent"), "counts": session["counts"],
            "calls": [{**call, "started": iso(call.get("started")), "ended": iso(call.get("ended"))}
                      for call in session["calls"]]})

    def _write_photo(self, folder, name, jpeg):
        self._replace(self.folder / folder / name, jpeg)

    # ------------------------------------------------------------ the size of the archive

    def _free(self):
        path = self.folder
        while not path.exists() and path != path.parent:
            path = path.parent  # the archive's folder appears with its first session
        return shutil.disk_usage(path).free

    def stored(self):
        """The sessions of the archive, oldest first: (name, local time the name says)."""
        found = []
        try:
            months = sorted(p for p in self.folder.iterdir() if MONTH_DIR.match(p.name) and p.is_dir()
                            and not p.is_symlink())
        except OSError:
            return found
        for month in months:
            try:
                paths = sorted(month.iterdir())
            except OSError:
                continue
            for path in paths:
                m = SESSION_DIR.match(path.name)
                if m and path.is_dir() and not path.is_symlink():
                    try:
                        when = datetime.datetime(*(int(x) for x in m.groups()[:6]))
                    except ValueError:
                        continue
                    found.append((f"{month.name}/{path.name}", when))
        return sorted(found, key=lambda s: (s[1], s[0]))

    def clean(self):
        """Deletes the sessions past the age limit, then the oldest ones while the card is short of free space.
        The session that can still go on is never deleted; one whose timeout has passed is closed first and is
        then like any other: a speaker nobody calls would keep its last session for ever. Not during a call."""
        if not self.folder:
            return
        with self.lock:
            if self.current and not self.resumable():
                return self._finish(self.current, self.clock())  # the cleaning follows it
        self._put(self._clean)

    def _size(self, name):
        return sum(f.stat().st_size for f in (self.folder / name).rglob("*") if f.is_file() and not f.is_symlink())

    def _delete(self, name, why):
        if not self._is_session(name):
            return
        shutil.rmtree(self.folder / name)
        try:
            (self.folder / name).parent.rmdir()  # the month, when that was its last session
        except OSError:
            pass
        self.log(f"[SESSIONS] deleted {name}: {why}")

    def _clean(self):
        with self.lock:
            kept = self.current and self.current.get("folder")
        sessions = [s for s in self.stored() if s[0] != kept]
        if self.keep_days:
            limit = self.local(self.clock()).replace(tzinfo=None) - datetime.timedelta(days=self.keep_days)
            for name, when in [s for s in sessions if s[1] < limit]:
                self._delete(name, f"older than {self.keep_days:g} days")
            sessions = [s for s in sessions if s[1] >= limit]
        if not self.min_free or not sessions:
            return
        short = self.min_free - self.free()
        if short <= 0:
            return
        sizes = {name: self._size(name) for name, _ in sessions}
        if sum(sizes.values()) < short:
            # the card was filled by something else: deleting the whole archive would not free enough
            return self.log(f"[SESSIONS] {short / GB:.2f} GB short of the free space limit, the archive holds only "
                            f"{sum(sizes.values()) / GB:.2f} GB: nothing deleted")
        for name, _ in sessions:
            if short <= 0:
                break
            self._delete(name, "the card is short of free space")
            short -= sizes[name]


class Call:
    """One call. Reports may come from any thread; nothing here blocks on the card."""

    def __init__(self, sessions, how, started, candidate):
        self.sessions = sessions
        self.how = how
        self.started = started
        self.candidate = candidate  # the session this call tries to go on with
        self.session = None
        self.card = None  # this call in the session's card, once something was said
        self.resumed = False
        self.replayed = 0
        self.forgotten = False
        self.over = False

    @property
    def resume_id(self):
        """The xAI conversation to connect to (`&conversation_id=`), None for a new one."""
        return self.candidate["id"] if self.candidate else None

    def connected(self, conversation_id, replayed=0, model=None, voice=None):
        """The server's answer: the id of `conversation.created` and how many items of history it replayed.
        True when the call goes on with the earlier session."""
        s = self.sessions
        with s.lock:
            if self.session:  # a reconnection within the call: see reconnected()
                return self.resumed
            self.replayed = int(replayed or 0)
            old = self.candidate
            if old and s.current is not old:
                old = None  # another call closed it meanwhile
            if old and conversation_id == old["id"] and (self.replayed or not old["kept"]):
                self.session, self.resumed = old, True
            else:
                if old:
                    self.forgotten = True
                    s._finish(old, self.started)
                    s.log(f"[SESSIONS] xAI has forgotten {old['folder']}: a new session")
                self.session = self._new_session(conversation_id, self.started)
            self.session.update({k: v for k, v in (("model", model), ("voice", voice)) if v})
            return self.resumed

    @property
    def agent_id(self):
        """The text agent's session (src/agent.py) this conversation has worked with, None when it has none yet:
        what a call that goes on with the conversation opens the agent into."""
        with self.sessions.lock:
            return self.session.get("agent") if self.session and self.resumed else None

    def set_agent(self, agent_id):
        """The text agent's session of this conversation, for its next calls."""
        s = self.sessions
        with s.lock:
            if self.over or not self.session or self.session.get("agent") == agent_id:
                return
            self.session["agent"] = agent_id
            if self.card:  # the session is on record already; else it goes there with its first event
                copy = self._copy()
                s._put(s._write_card, copy)
                s._put(s._write_current, copy)

    def agent(self, text, task=None, status=None):
        """What the text agent answered after the tool call that gave it the task had returned: it was told to
        the voice model as a message of its own, which xAI keeps like a turn."""
        self._event("agent", text=one_line(text), **({"task": one_line(task, 300)} if task else {}),
                    **({"status": status} if status else {}))

    @staticmethod
    def _new_session(conversation_id, started, **known):
        return {"id": conversation_id, "folder": None, "started": started, "last": started, "kept": 0, "calls": [],
                "counts": {"user": 0, "assistant": 0, "tools": 0, "photos": 0}, **known}

    # ------------------------------------------------------------ what was said and done

    def user(self, text):
        self._event("user", text=one_line(text))

    def assistant(self, text, interrupted=False, heard_s=None, of_s=None):
        """An answer. `interrupted`: the user talked over it, `heard_s` of its `of_s` seconds were played."""
        fields = {"text": one_line(text)}
        if interrupted:
            fields["interrupted"] = True
            if heard_s is not None:
                fields["heard_s"] = round(float(heard_s), 1)
            if of_s is not None:
                fields["of_s"] = round(float(of_s), 1)
        self._event("assistant", **fields)

    def tool_call(self, name, arguments=None, call_id=None):
        self._event("tool_call", name=name, arguments=arguments, **({"call_id": call_id} if call_id else {}))

    def tool_result(self, name, output=None, call_id=None, photo=None):
        """`photo`: what photo() returned for the frame this tool sent."""
        self._event("tool_result", name=name, output=output, **({"call_id": call_id} if call_id else {}),
                    **({"photo": photo} if photo else {}))

    def photo(self, jpeg, label="look"):
        """Keeps a frame; returns its path inside the session's folder, None without an archive."""
        s = self.sessions
        with s.lock:
            if not s.folder or not self._open():
                return None
            when = s.local(s.clock())
            taken = self.session.setdefault("photo_names", [])
            name = base = f"photos/{when:%H-%M-%S}_{re.sub(r'[^0-9A-Za-z_-]+', '_', str(label)) or 'photo'}"
            n = 1
            while name + ".jpg" in taken:
                n += 1
                name = f"{base}-{n}"
            name += ".jpg"
            taken.append(name)
            self.session["counts"]["photos"] += 1
            s._put(s._write_photo, self.session["folder"], name, bytes(jpeg))
            return name

    def cut(self, heard_s=None, of_s=None):
        """The answer reported last was talked over after all of it had come: `heard_s` of its `of_s` s were played."""
        if self.card and not self.over:
            self._event("interrupted", **({} if heard_s is None else {"heard_s": round(float(heard_s), 1)}),
                        **({} if of_s is None else {"of_s": round(float(of_s), 1)}))

    def reconnected(self, why, replayed=0):
        """The connection dropped mid-call and was opened again into the same conversation, of which xAI replayed
        `replayed` items. True when the conversation goes on. False when xAI came back without the history it
        had: the model remembers nothing now, so the session is closed and the call goes on in a new one."""
        s = self.sessions
        with s.lock:
            if self.over or not self.session:
                return True
            replayed = int(replayed or 0)
            if replayed or not self.session["kept"]:
                if self.card:
                    self._event("reconnect", why=one_line(why), replayed=replayed)
                return True
            old, now = self.session, s.clock()
            self._event("reconnect", why=one_line(why), replayed=0, forgotten=True)
            self.card.update(ended=now, why="dropped")
            self._write("call_end", now, {"why": "dropped", "detail": "xAI came back without the history"},
                        f"--- звонок окончен {s.local(now):%H:%M:%S}: {WHY['dropped']} ---\n")
            s._finish(old, now)
            s.log(f"[SESSIONS] xAI has forgotten {old['folder']} in the middle of a call: a new session from here")
            # the text agent's session is carried over: Grok still has all of its own, whatever xAI has forgotten
            self.session = self._new_session(old["id"], now,
                                             **{k: old[k] for k in ("model", "voice", "agent") if k in old})
            self.card, self.started, self.resumed, self.replayed, self.forgotten = None, now, False, 0, True
            return False

    def touch(self):
        """Something just happened in the conversation: the pause that ends the session counts from now."""
        s = self.sessions
        with s.lock:
            if self.card and not self.over:
                self.session["last"] = s.clock()
                s._put(s._write_current, self._copy())

    def end(self, why="", detail=""):
        """The call is over: `why` is a code of WHY, `detail` words for the log. The session stays open: the next
        call within the timeout goes on with it."""
        s = self.sessions
        with s.lock:
            if self.over:
                return
            self.over = True
            if not self.card:
                return  # nothing was said: no trace
            now = s.clock()
            words = WHY.get(why, one_line(why))
            self.card.update(ended=now, why=why)
            self._write("call_end", now, {"why": why, **({"detail": one_line(detail)} if detail else {})},
                        f"--- звонок окончен {s.local(now):%H:%M:%S}{': ' + words if words else ''} ---\n")
            copy = self._copy()
            s._put(s._write_card, copy)
            s._put(s._write_current, copy)

    # ------------------------------------------------------------ inside

    def _copy(self):
        return json.loads(json.dumps(self.session))

    def _open(self):
        """Puts the call (and a new session) on record with its first event. False before connected()."""
        s = self.sessions
        if self.over or not self.session:
            return False  # a report that comes after the call's end (a tool still at work) is dropped
        if self.card:
            return True
        session = self.session
        if s.current is not session:
            if s.current:
                s._finish(s.current, self.started)
            session["folder"] = s._new_folder(session["started"])
            s.current = session
            when = s.local(session["started"])
            s._put(s._append, session["folder"], "transcript.md",
                   f"# {when.day} {MONTHS[when.month - 1]} {when.year}, {when:%H:%M}\n\n")
        self.card = {"n": len(session["calls"]) + 1, "started": self.started, "ended": None, "how": self.how,
                     "why": None, "resumed": self.resumed, "replayed": self.replayed}
        session["calls"].append(self.card)
        start = {"how": self.how, "resumed": self.resumed, "replayed": self.replayed}
        if self.forgotten:
            start["forgotten"] = True  # the earlier session was within the timeout, the server had dropped it
        how = HOW.get(self.how, self.how)
        head = f"--- звонок {self.card['n']}, {s.local(self.started):%H:%M:%S}{': ' + how if how else ''} ---\n"
        self._write("call_start", self.started, start, head if self.card["n"] > 1 else "")
        s._put(s._write_card, self._copy())
        return True

    @staticmethod
    def _heard(fields):
        if "heard_s" not in fields:
            return ""
        return f": прозвучало {fields['heard_s']:g}" + (f" из {fields['of_s']:g}" if "of_s" in fields else "") + " с"

    @staticmethod
    def _heard_text(fields):
        """For the transcript: of an answer that was talked over, about as much of the text as was played.
        xAI sends an answer many times faster than it sounds, so most of what had come was never heard;
        events.jsonl has all of it."""
        text, heard, whole = fields["text"], fields.get("heard_s"), fields.get("of_s")
        if not fields.get("interrupted") or heard is None or not whole or heard >= whole:
            return text
        part = text[:int(len(text) * heard / whole)]
        return (part.rsplit(" ", 1)[0] if " " in part else part) + " …"

    def _write(self, kind, when, fields, line):
        s = self.sessions
        record = {"t": s.stamp(when), "call": self.card["n"], "type": kind, **fields}
        s._put(s._append, self.session["folder"], "events.jsonl", json.dumps(record, ensure_ascii=False) + "\n")
        if line:
            s._put(s._append, self.session["folder"], "transcript.md", line)

    def _event(self, kind, **fields):
        s = self.sessions
        with s.lock:
            if not self._open():
                return
            now = s.clock()
            clock = f"{s.local(now):%H:%M:%S}"
            counts = self.session["counts"]
            if kind == "user":
                line = f"{clock}  {WHO[kind]:<7}{fields['text']}\n"
            elif kind == "assistant":
                note = f" [перебили{self._heard(fields)}]" if fields.get("interrupted") else ""
                line = f"{clock}  {WHO[kind]:<7}{self._heard_text(fields)}{note}\n"
            elif kind == "tool_call":
                line = f"{clock}         → {fields['name']}({compact(fields.get('arguments') or {})})\n"
            elif kind == "tool_result":
                line = (f"{clock}         ← {fields['name']}: {compact(fields.get('output'))}"
                        + (f"  {fields['photo']}" if fields.get("photo") else "") + "\n")
            elif kind == "agent":
                line = f"{clock}         ⇐ агент: {fields['text']}\n"
            elif kind == "interrupted":
                line = f"{clock}         (перебили{self._heard(fields)})\n"
            elif kind == "reconnect":
                line = f"{clock}         (связь оборвалась и восстановлена" \
                       + ("; xAI не помнит разговор)\n" if fields.get("forgotten") else ")\n")
            else:
                line = f"{clock}         ({kind}: {compact(fields)})\n"
            if kind in ("user", "assistant"):
                counts[kind] += 1
                self.session["last"] = now
            elif kind == "tool_call":
                counts["tools"] += 1
            # what xAI keeps of it: nothing of an answer that was talked over
            if kind in ("user", "tool_result", "agent") or (kind == "assistant" and not fields.get("interrupted")):
                self.session["kept"] += 1
            self._write(kind, now, fields, line)
            if kind in ("user", "assistant", "tool_result", "agent"):
                s._put(s._write_current, self._copy())


def main():
    p = argparse.ArgumentParser(description="The archive of the live mode's sessions.")
    p.add_argument("--clean", action="store_true", help="delete what the age and free space limits say")
    p.add_argument("--last", type=int, default=10, help="how many of the latest sessions to list")
    args = p.parse_args()
    sessions = Sessions.from_env()
    if not sessions.folder:
        return print("the archive is off (RASPIDR_SESSIONS_DIR is empty)")
    if args.clean:
        sessions.clean()
        sessions.wait()
    stored = sessions.stored()
    open_one = sessions.resumable()
    print(f"{sessions.folder}: {len(stored)} sessions, timeout {sessions.timeout / 60:g} min, kept "
          f"{sessions.keep_days:g} days, free {sessions.free() / GB:.1f} GB (limit {sessions.min_free / GB:g} GB)")
    print("open: " + (f"{open_one['folder']}, {(time.time() - open_one['last']) / 60:.1f} min since the last thing "
                      "said" if open_one else "none"))
    for name, _ in stored[-args.last:]:
        try:
            card = json.loads((sessions.folder / name / "session.json").read_text(encoding="utf-8"))
            counts = card.get("counts") or {}
            print(f"  {name}  calls {len(card.get('calls') or [])}, you {counts.get('user', 0)}, "
                  f"assistant {counts.get('assistant', 0)}, tools {counts.get('tools', 0)}, "
                  f"photos {counts.get('photos', 0)}")
        except (OSError, ValueError):
            print(f"  {name}  (no session.json)")


if __name__ == "__main__":
    main()
