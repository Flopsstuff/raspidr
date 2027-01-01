#!/usr/bin/env python3
"""
Golden data for the Rust ring: what src/leds.py draws, frame by frame. Run it again whenever leds.py changes:

    python3 crates/knob/tests/golden/gen.py

frames.txt   — the pure frame functions:  <name> <args…> <t> | <r,g,b> × 6   (or `-` for None: the overlay is over)
scenario.txt — leds.Ring driven by a fake clock, as its render thread would at 25 FPS:
               cmd <now> <command…>   then   frame <now> | <r,g,b> × 7
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "src"))
import leds  # noqa: E402


def px(frame):
    return "-" if frame is None else " ".join(",".join(str(c) for c in p) for p in frame)


def steps(stop, step):
    return [i * step for i in range(int(stop / step) + 1)]


with open(os.path.join(HERE, "frames.txt"), "w") as f:
    for mode in leds.MODES:
        for t in steps(3.0, 0.037):
            f.write(f"mode {mode} {t!r} | {px(leds.outer_frame(mode, t))}\n")
    for t in steps(1.1, 0.013):
        f.write(f"wake_off {t!r} | {px(leds.wake_off_frame(t))}\n")
        f.write(f"wake_on {t!r} | {px(leds.wake_on_frame(t))}\n")
    for level in range(1, 25):
        for bump in (0, 1):
            for t in (0.0, 0.05, 0.15, 0.25, 0.35, 0.5, 1.5, 1.7, 1.85, 1.95):
                f.write(f"volume {level} 24 {bump} {t!r} | {px(leds.volume_frame(level, 24, t, bool(bump)))}\n")
    for soc in (0.0, 1.0, 3.2734375, 17.0, 33.3, 50.0, 76.40234375, 99.0, 100.0):
        for t in (0.0, 0.05, 0.1, 0.2, 1.0, 2.5, 2.7, 2.85, 2.95):
            f.write(f"battery {soc!r} {t!r} | {px(leds.battery_frame(soc, t))}\n")
    for plugged in (0, 1):
        for t in steps(1.25, 0.017):
            f.write(f"power {plugged} {t!r} | {px(leds.power_frame(bool(plugged), t))}\n")

# the Ring class on a fake clock: commands at 25 FPS tick numbers, in the order the knob would issue them
SCRIPT = {
    0: ["status 160,0,0"],
    5: ["mode greet"],
    20: ["mode listen"],
    30: ["overlay volume 12 24 0"],
    33: ["overlay volume 13 24 0"],
    60: ["mode think", "badge 255,70,0"],
    90: ["mode speak", "overlay wake_off"],
    95: ["status 0,0,0"],
    130: ["mode off"],
    134: ["overlay battery 76.40234375"],
    150: ["mode error", "badge -"],
    200: ["overlay power 1"],
    215: ["overlay volume 24 24 1"],
    240: ["mode think_long", "overlay wake_on"],
    280: ["mode off"],
    300: ["overlay power_forever"],
    370: ["mode listen"],
}
OVERLAYS = {
    "wake_on": lambda a: leds.wake_on_frame,
    "wake_off": lambda a: leds.wake_off_frame,
    "volume": lambda a: (lambda t: leds.volume_frame(int(a[0]), int(a[1]), t, a[2] == "1")),
    "battery": lambda a: (lambda t: leds.battery_frame(float(a[0]), t)),
    "power": lambda a: (lambda t: leds.power_frame(a[0] == "1", t)),
    "power_forever": lambda a: (lambda t: leds.power_frame(False, t % 1.2)),
}


def color(arg):
    return None if arg == "-" else tuple(int(c) for c in arg.split(","))


clock = [0.0]
leds.time.time = lambda: clock[0]
ring = leds.Ring("off")  # no backend and no thread: we call _frame ourselves
with open(os.path.join(HERE, "scenario.txt"), "w") as f:
    for tick in range(400):
        clock[0] = now = 1000.0 + tick * 0.04
        for cmd in SCRIPT.get(tick, []):
            f.write(f"cmd {now!r} {cmd}\n")
            name, *args = cmd.split()
            if name == "mode":
                ring.set_mode(args[0])
            elif name == "overlay":
                ring.overlay(OVERLAYS[args[0]](args[1:]))
            elif name == "badge":
                ring.set_badge(color(args[0]))
            elif name == "status":
                ring.set_status(color(args[0]))
        frame = ring._frame(now)
        ring.last = frame
        f.write(f"frame {now!r} | {px(frame)}\n")
