"""
Assistant controls: the "interrupt" button (event) and the wake word switch (awake).

KnobLink        — Pi: the knob service (src/knob.py) owns the encoder and the ring; this is its client over a unix
                  socket. Also stands in for leds.Ring (set_mode/log) — ring modes go to the knob.
WakeLink        — Pi, RASPIDR_WAKE=rust: the wake word service (crates/wake) owns the microphone while the assistant
                  waits; this is its client — it hears "the phrase was said" and asks for a pause during a dialog.
InterruptButton — standalone: encoder button on GPIO23 via pigpiod / Enter on the Mac; the wake word is always on.
"""
import os
import socket
import sys
import threading
import time

BUTTON_GPIO = 23
KNOB_SOCKET = os.environ.get("KNOB_SOCKET", "/tmp/raspidr-knob.sock")
WAKE_SOCKET = os.environ.get("WAKE_SOCKET", "/tmp/raspidr-wake.sock")


class KnobLink:
    RETRY_S = 2.0

    def __init__(self, path=KNOB_SOCKET):
        self.path = path
        self.event = threading.Event()  # short press: interrupt when busy, listen when idle
        self.double = threading.Event()  # second click of a double click (the knob shows the battery)
        self.summon = threading.Event()  # Triki token button: interrupt when busy, greeting + listening when idle
        self.awake = threading.Event()  # wake word and microphone on (long press toggles)
        self.awake.set()
        self.want_awake = None  # the state set_awake asked the knob for and the knob has not confirmed yet
        self.battery = None  # (percent or None — the gauge doesn't answer, charging) from the knob; None — no word yet
        self.volume = None  # (level 1.., levels) from the knob; None — no word yet
        self.volume_news = threading.Event()  # the knob has answered a `volume` request
        self.mode = "off"
        self.sock = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------------------ leds.Ring interface

    def set_mode(self, mode):
        with self.lock:
            self.mode = mode
            self._send(f"mode {mode}")

    def log(self, msg):
        print(msg, flush=True)

    def set_volume(self, arg, timeout=1.5):
        """Asks the knob for a volume: a level "1".."24", or steps "+2" / "-3". Returns (level, levels) as the knob
        answered that request (`volume … asked`: a report of a turn of the encoder on its way doesn't count), or
        None when it did not (no knob, an old knob)."""
        self.volume_news.clear()
        with self.lock:
            self._send(f"volume {arg}")
        return self.volume if self.volume_news.wait(timeout) else None

    def set_awake(self, awake, timeout=2.0):
        """Switches the wake word and the microphone on / off — what the knob's long press does. self.awake changes
        at once, so the assistant obeys even while the knob is away (restarting); the knob is asked too, and asked
        again on every reconnect until it says the same: it owns the ring, the sound and the state that survives
        a restart. True — the knob confirmed within `timeout` s."""
        with self.lock:
            self.want_awake = awake
            (self.awake.set if awake else self.awake.clear)()
            self._send("wake " + ("on" if awake else "off"))
        deadline = time.monotonic() + timeout
        while self.want_awake is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        return self.want_awake is None

    # ------------------------------------------------------------ connection

    def _send(self, line):
        """Under self.lock. No connection — dropped: the current mode is resent on reconnect."""
        if self.sock:
            try:
                self.sock.sendall((line + "\n").encode())
            except OSError:
                pass

    def _run(self):
        warned = False
        while not self.stopped.is_set():
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.path)
            except OSError:
                s.close()
                if not warned:
                    self.log(f"[KNOB] service unavailable ({self.path}) — no ring and no button, waiting")
                    warned = True
                self.stopped.wait(self.RETRY_S)
                continue
            warned = False
            with self.lock:
                self.sock = s
                self._send(f"mode {self.mode}")  # the knob may have restarted: bring the ring back
                if self.want_awake is not None:  # …and a microphone switch it never heard of
                    self._send("wake " + ("on" if self.want_awake else "off"))
            self.log("[KNOB] connected")
            try:
                for line in s.makefile(encoding="utf-8"):
                    self._handle(line.strip())
            except OSError:
                pass
            with self.lock:
                self.sock = None
            s.close()
            if not self.stopped.is_set():
                # the wake word state stays as it was: the knob sends it again on reconnect
                self.log("[KNOB] link lost")

    def _handle(self, line):
        if line == "press":
            self.event.set()
        elif line == "double":
            self.double.set()
        elif line == "summon":
            self.summon.set()
        elif line in ("wake on", "wake off"):
            on = line == "wake on"
            with self.lock:
                # while a switch we asked for is unconfirmed, the knob's other state is old news (what it sends
                # on connect), not a long press: it must not switch the microphone back
                if self.want_awake is None or self.want_awake == on:
                    self.want_awake = None
                    (self.awake.set if on else self.awake.clear)()
        elif line.startswith("volume "):
            parts = line.split()[1:]
            if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]):
                self.volume = (int(parts[0]), int(parts[1]))
                if parts[2:] == ["asked"]:
                    self.volume_news.set()
        elif line.startswith("battery "):
            _, soc, power = (line.split() + ["", ""])[:3]
            self.battery = (int(soc) if soc.isdigit() else None, power == "charger")

    def close(self):
        self.stopped.set()
        with self.lock:
            if self.sock:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class WakeLink:
    """Client of the wake word service (crates/wake, bin/raspidr-wake). The service tells when the wake phrase was
    said (`wake <score>`); the assistant tells it to let go of the microphone and the models for the time of a dialog
    (`pause` / `resume`). The protocol is in crates/wake/src/server.rs."""

    RETRY_S = 2.0
    FRESH_S = 1.0  # a firing older than this is not acted on: the loop was busy with something else

    def __init__(self, path=WAKE_SOCKET, log=print):
        self.path, self.log = path, log
        self.fired = threading.Event()  # something to take(); also wakes the assistant's loop before its tick
        self.heard = None  # (score, when) of the last firing not taken yet
        self.paused = False  # what the assistant wants; sent again on every reconnect
        self.sock = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def take(self):
        """The score of a firing since the last call, None when there was none."""
        with self.lock:
            heard, self.heard = self.heard, None
            self.fired.clear()
        return heard[0] if heard and time.monotonic() - heard[1] <= self.FRESH_S else None

    def pause(self, paused):
        """True: a dialog is on — the service closes the microphone and unloads its models. False: listen again.
        A firing not taken by then is forgotten either way (and `fired` must not stay set: the assistant's loop
        waits on it for its tick)."""
        with self.lock:
            if paused == self.paused:
                return
            self.paused = paused
            self.heard = None
            self.fired.clear()
            self._send("pause" if paused else "resume")

    def _send(self, line):
        """Under self.lock. No connection — dropped: the wanted state is sent on reconnect."""
        if self.sock:
            try:
                self.sock.sendall((line + "\n").encode())
            except OSError:
                pass

    def _run(self):
        warned = False
        while not self.stopped.is_set():
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.path)
            except OSError:
                s.close()
                if not warned:
                    self.log(f"[WAKE] service unavailable ({self.path}) — no wake word, waiting")
                    warned = True
                self.stopped.wait(self.RETRY_S)
                continue
            warned = False
            with self.lock:
                self.sock = s
                if self.paused:  # the service may have restarted in the middle of a dialog
                    self._send("pause")
            self.log("[WAKE] service connected")
            try:
                for line in s.makefile(encoding="utf-8"):
                    self._handle(line.strip())
            except OSError:
                pass
            with self.lock:
                self.sock = None
            s.close()
            if not self.stopped.is_set():
                self.log("[WAKE] service link lost")

    def _handle(self, line):
        kind, _, rest = line.partition(" ")
        if kind == "wake":
            try:
                score = float(rest)
            except ValueError:
                return
            with self.lock:
                if not self.paused:
                    self.heard = (score, time.monotonic())
                    self.fired.set()
        elif line == "state waiting":
            self.log("[WAKE] the service cannot listen (no microphone or no models) — see its log")

    def close(self):
        self.stopped.set()
        with self.lock:
            if self.sock:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class InterruptButton:
    """Pi: encoder button on GPIO23 via pigpiod (PUD_UP, press = falling edge, 100 µs glitch filter). Mac: Enter."""

    def __init__(self):
        self.event = threading.Event()
        self.double = threading.Event()  # never set: no double click here
        self.summon = threading.Event()  # never set: no Triki token here
        self.awake = threading.Event()
        self.awake.set()
        self.battery = None  # no knob — the battery is unknown
        self.pi = self.cb = None
        if sys.platform == "darwin":
            if sys.stdin.isatty():
                threading.Thread(target=self._stdin, daemon=True).start()
            return
        try:
            import pigpio
            self.pi = pigpio.pi()
            if not self.pi.connected:
                raise RuntimeError("pigpiod is not running")
            self.pi.set_mode(BUTTON_GPIO, pigpio.INPUT)
            self.pi.set_pull_up_down(BUTTON_GPIO, pigpio.PUD_UP)
            self.pi.set_glitch_filter(BUTTON_GPIO, 100)
            self.cb = self.pi.callback(BUTTON_GPIO, pigpio.FALLING_EDGE, lambda *_: self.event.set())
        except Exception as e:
            print(f"[BTN] button unavailable: {e}", file=sys.stderr)
            self.pi = None

    def _stdin(self):
        for _ in sys.stdin:
            self.event.set()

    def close(self):
        if self.cb:
            self.cb.cancel()
        if self.pi:
            self.pi.set_glitch_filter(BUTTON_GPIO, 0)
            self.pi.stop()
