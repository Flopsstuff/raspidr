"""
The speaker's camera. It was made for the live conversation's `look` tool, which is gone: the voice model's
partner, the text agent (src/agent.py), is to take the camera over, and until then nothing starts it.

Taking one photo is slow on the Pi Zero 2 W: rpicam-still needs about seven seconds to start, and four for a shot even
when it is already running (it reconfigures the sensor for every one). So for the length of a conversation rpicam-vid
runs instead and writes two JPEG frames a second into RAM (/dev/shm, four files reused in turn): a "photo" is then the
newest frame that is whole, at most FRESH (1.2 s) old, and costs nothing to take. That is about 8 % of one core and
no writes to the SD card. It stops with the conversation.

The sensor mode is 2312x1736, the whole field binned (Arducam OV64A40), scaled down to what a vision model needs.

    python src/camera.py [out.jpg]     three shots, with the time each took
"""
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time

MODE = "2312:1736"
FPS = 2
FILES = 4  # frames kept, reused in turn
START_WAIT = 15.0  # s rpicam-vid has for its first frame
SETTLE = 1.5  # s after the first frame before a photo counts: exposure and focus are still moving
FRESH = 1.2  # s a frame may be old


class Camera:
    def __init__(self, width=1156, height=868, quality=80):
        base = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
        self.dir = pathlib.Path(base) / f"raspidr-look-{os.getpid()}"
        self.proc = None
        self.lock = threading.Lock()  # start() and close() come from different threads
        self.closed = False  # close() is final: a `look` still under way must not start the camera again
        self.first_at = None  # when the first whole frame was seen
        self.last = ""  # the last line rpicam-vid said, for the error
        self.cmd = ["rpicam-vid", "-n", "-t", "0", "--codec", "mjpeg", "--segment", "1", "--wrap", str(FILES),
                    "--framerate", str(FPS), "--mode", MODE, "--width", str(width), "--height", str(height),
                    "-q", str(quality), "--autofocus-mode", "continuous", "-o", str(self.dir / "f%d.jpg")]

    @staticmethod
    def available():
        return shutil.which("rpicam-vid") is not None

    def start(self):
        """Starts rpicam-vid; its first frame comes about three seconds later (shot() waits for it). Returns the
        process. Raises RuntimeError once the camera has been closed."""
        with self.lock:
            if self.closed:
                raise RuntimeError("the camera is closed")
            if self.proc is None or self.proc.poll() is not None:
                self.dir.mkdir(mode=0o700, exist_ok=True)
                self.first_at = None
                self.proc = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.PIPE)
                threading.Thread(target=self._drain, args=(self.proc,), daemon=True).start()
            return self.proc

    def _drain(self, proc):
        """Reads what rpicam-vid says, so that its pipe never fills."""
        for raw in proc.stderr:
            line = raw.decode(errors="replace").strip()
            if line:
                self.last = line

    def _newest(self):
        """(mtime, bytes) of the newest frame that is whole (ends with JPEG's end marker), or None."""
        frames = []
        for path in self.dir.glob("f*.jpg"):
            try:
                frames.append((path.stat().st_mtime, path))
            except OSError:
                pass
        for mtime, path in sorted(frames, reverse=True):
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if len(data) > 1000 and data.endswith(b"\xff\xd9"):
                return mtime, data
        return None

    def shot(self):
        """A photo as JPEG bytes: the newest frame, no older than FRESH. Raises RuntimeError when the camera gives
        none."""
        proc = self.start()
        deadline = time.monotonic() + START_WAIT
        while time.monotonic() < deadline:
            if self.closed:
                raise RuntimeError("the camera is closed")
            if proc.poll() is not None:
                raise RuntimeError(f"the camera stopped: {self.last or f'exit code {proc.returncode}'}")
            frame = self._newest()
            if frame:
                if self.first_at is None:
                    self.first_at = time.monotonic()
                if time.monotonic() - self.first_at >= SETTLE and time.time() - frame[0] <= FRESH:
                    return frame[1]
            time.sleep(0.05)
        raise RuntimeError(f"the camera gave no frame within {START_WAIT:g} s" + (f" ({self.last})" if self.last else ""))

    def close(self):
        """Stops the camera for good."""
        with self.lock:
            self.closed = True
            proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


if __name__ == "__main__":
    camera = Camera()
    t0 = time.monotonic()
    camera.start()
    try:
        for i in range(3):
            t1 = time.monotonic()
            photo = camera.shot()
            print(f"shot {i + 1}: {len(photo)} bytes, {time.monotonic() - t1:.2f} s "
                  f"({time.monotonic() - t0:.1f} s since the start)", flush=True)
            time.sleep(1.0)
        if len(sys.argv) > 1:
            with open(sys.argv[1], "wb") as out:
                out.write(photo)
    finally:
        camera.close()
