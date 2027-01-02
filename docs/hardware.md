# Hardware

Context about the device the project will run on. Collected on 2026-09-26 from the live system
and from the old project `~/sharm` (which also contains `client/pizero2w/`, the previous software for this same hardware).

## Access

- `ssh $PI_HOST` (host from `.env`), passwordless sudo, Wi-Fi only.
- Old project: `~/sharm` on the Pi itself (git, binary assets in git-lfs). Python venv: `~/venv`
  (created with `--system-site-packages`, needed for the system `python3-pigpio` / `python3-smbus`).
- `~/.env` exports `PV_ACCESS_KEY` (Picovoice); `source ~/.env` before running the wake word.
- **RaspiDR:** `~/$PI_DIR` (default `~/raspidr`, deployed with `./deploy.sh` from the Mac), venv `.venv`, keys in `.env` there.
  Architecture: [architecture.md](architecture.md); wake word training: [wakeword_training.md](wakeword_training.md).

## Board and OS

| | |
|---|---|
| Board | Raspberry Pi Zero 2 W Rev 1.0 |
| RAM | 416 MB + 512 MB swap (`/var/swap`) — **memory is tight**, can't handle heavy processes |
| OS | Debian 12 bookworm, arm64, kernel `6.12.47+rpt-rpi-v8` |
| Python | 3.11.2 |
| Wi-Fi | `wlan0` |

The system hasn't been updated since 2025-09-30 (last `apt`). The clock uses `fake-hwclock`; after a long
downtime the time at boot is "old" at first, then syncs via NTP.

### `/boot/firmware/config.txt` (relevant parts)

```
dtparam=i2c_arm=on
dtparam=i2s=on
dtparam=spi=on
enable_uart=1
dtparam=audio=on
dtoverlay=vc4-kms-v3d
arm_64bit=1
[all]
dtoverlay=i2s-mmap
dtoverlay=wm8960-soundcard
#dtoverlay=w1-gpio         # removed 2026-09-27: no sensors, and w1_bus_master polled GPIO4 at ~30% of a core
camera_auto_detect=0       # since 2027-01-01 (was 1): the auto-detection doesn't know this sensor
dtoverlay=ov64a40,link-frequency=360000000,rotation=0
```

## Components

| Component | Interface | Pins (BCM) | Status as of 2026-09-26 |
|---|---|---|---|
| WM8960 Audio Codec HAT (SB Components) | I2S + I2C1 `0x1a` | 18, 19, 20, 21 (I2S), 2/3 (I2C), 17 | ✅ working, `card 0` |
| TPA3118 amplifier | analog, after the WM8960 | — | — |
| UPS-Lite V1.3 (XiaoJ), CW2015 fuel gauge | I2C1 `0x62` + power-good | 2/3 (I2C), 4 | ✅ working |
| NeoPixel ring, 7 × WS2812B, GRB | SPI MOSI | 10 | ✅ SPI enabled |
| Rotary encoder with button | GPIO via `pigpiod` (Python knob) or kernel edge events (Rust knob) | A=27, B=22, BTN=23 | — |
| 1-Wire | `w1-gpio` | 4 | overlay removed 2026-09-27 (unused, see below) |

### Pinout (40-pin header)

```
+-----+-----------+---------+     +-----+-----------+---------+
| Pin |   Name    |         |     | Pin |   Name    |         |
+-----+-----------+---------+     +-----+-----------+---------+
|  1  |  3.3V     |         |     |  2  |  5V       |         |
|  3  |  SDA1     | WM8960* |     |  4  |  5V       | Neopix  |
|  5  |  SCL1     | WM8960* |     |  6  |  GND      | Neopix  |
|  7  |  GPIO4    | UPS     |     |  8  |  TXD0     |         |
|  9  |  GND      |         |     | 10  |  RXD0     |         |
| 11  |  GPIO17   | WM8960_ |     | 12  |  GPIO18   | WM8960  |
| 13  |  GPIO27   | Enc_A   |     | 14  |  GND      | Enc_Gnd |
| 15  |  GPIO22   | Enc_B   |     | 16  |  GPIO23   | Enc_Btn |
| 17  |  3.3V     | Enc_Vcc |     | 18  |  GPIO24   | WM8960? |
| 19  |  MOSI     | Neopix  |     | 20  |  GND      | WM8960  |
| 21  |  MISO     |         |     | 22  |  GPIO25   |         |
| 23  |  SCLK     |         |     | 24  |  CE0      |         |
| 25  |  GND      | WM8960  |     | 26  |  CE1      |         |
| 27  |  SDA0     |         |     | 28  |  SCL0     |         |
| 29  |  GPIO5    |         |     | 30  |  GND      |         |
| 31  |  GPIO6    |         |     | 32  |  GPIO12   |         |
| 33  |  GPIO13   |         |     | 34  |  GND      | WM8960  |
| 35  |  GPIO19   | WM8960  |     | 36  |  GPIO16   |         |
| 37  |  GPIO26   |         |     | 38  |  GPIO20   | WM8960  |
| 39  |  GND      |         |     | 40  |  GPIO21   | WM8960  |
+-----+-----------+---------+     +-----+-----------+---------+
```

Free: GPIO 5, 6, 12, 13, 16, 24(?), 25, 26, UART 14/15 (taken by `serial-getty@ttyS0`),
MISO/SCLK/CE0/CE1 (SPI is enabled, but only MOSI is used).

I2C buses: `/dev/i2c-1` (GPIO2/3, all devices are here), `/dev/i2c-2` (HDMI DDC, empty).

## WM8960 Audio HAT

- Info: https://learn.sb-components.co.uk/Audio-Codec-HAT-for-Raspberry-Pi
- Drivers:
  - codec: the **stock** `snd-soc-wm8960.ko` from the RPi kernel (`kernel/sound/soc/codecs/`);
  - card glue: since 2026-09-26, the **stock** `snd_soc_simple_card` from the kernel. The custom
    `snd_soc_wm8960_soundcard` (fork https://github.com/Fl0p/WM8960-Audio-HAT, dkms; a copy of simple-card
    patched for 6.12) is blacklisted in `/etc/modprobe.d/blacklist-wm8960-soundcard.conf`: it
    registered under the same name `asoc-simple-card`, so the stock one didn't load. Rollback: delete the file,
    reboot.
  - the `wm8960-soundcard.dtbo` overlay and the `wm8960-soundcard.service` service come from the Waveshare repository.
  - After switching to the stock glue, the right microphone channel started responding weakly to voice
    (see below); before that it was a flat noise floor. The reason for the difference is unknown.
- At boot, the `wm8960-soundcard.service` service (`/usr/bin/wm8960-soundcard`) waits for `0x1a` on I2C1,
  applies the overlay, recreates the symlinks `/etc/asound.conf` → `/etc/wm8960-soundcard/asound.conf`
  and `/var/lib/alsa/asound.state`, then runs `alsactl restore`. Log: `/var/log/wm8960-soundcard.log`.
  Two things follow from that last command, both seen on every boot:
  - **it exits 99 and the unit shows as failed**, though our card is restored: `alsactl restore` covers all cards,
    the HDMI one (`vc4hdmi`, from `vc4-kms-v3d`) has no section in the state file, gets ALSA's generic init, and
    that ends with `EXIT="99"` (`/usr/share/alsa/init/00main`). Harmless — the RaspiDR units are only ordered
    after it. `raspidr.sh install` adds a drop-in with `SuccessExitStatus=99`;
  - **it puts the speaker back to its maximum**: the state file it links in holds `Speaker` = 127, and the file
    `alsactl store` wrote at shutdown is removed first. Nothing restores the mixer after that, so the Rust knob
    (ordered after this unit) applies the volume it remembers. Don't restart the unit on a running speaker.
- ALSA: `pcm.!default` = asym, playback → `dmix` (`ipc_key 555555`) on `hw:wm8960soundcard`,
  capture → `dsnoop` 2ch (`ipc_key 666666`). Simultaneous playback and capture work.
- Card 0 mixer (`amixer -c 0`): `Speaker` (127 = +6 dB, see below), `Headphone` (0%), `Playback`,
  `Capture`. The card itself has no `Master` control, but `amixer set Master` (without `-c`, default
  device) works; the old `test_ai.py` used it to change the volume from the encoder. Hardware volume of the
  codec: `amixer -c 0 set Speaker 5%+`.
- The WM8960 is **write-only** over I2C: `i2cdetect -r` doesn't show it; with the driver loaded, the
  address shows up as `UU`.

Microphones (soldered on the HAT, inputs `LINPUT1`/`RINPUT1`, boost +20 dB since 2027-01-01 — it was +29 dB,
see [Audio on the Pi](architecture.md#audio-on-the-pi) — `Capture` +12 dB).
According to the schematic of the Waveshare reference board (https://files.waveshare.com/upload/f/fa/WM8960_Audio_HAT_Schematic.pdf;
the SB Components board appears to be a copy of it): two analog MEMS `AOS3729A`, powered directly from 3.3 V (not from
`MICBIAS`), each through its own chain: MIC2 → L5 → C21 → `LINPUT1` (L), MIC1 → L3 → C14 → `RINPUT1` (R).
`LINPUT2/3`, `RINPUT2/3` are not connected. The board is labeled LEFT / RIGHT. There is also a K1 button on GPIO17.
- How we investigated (2026-09-26): covering a mic with a finger barely works (sound gets around through the board); more reliable
  are scratching with a fingernail and disabling the input PGAs/`DATSEL` with a tone from the speakers as the source.
  Ruled out: the driver (the codec is stock, and the glue was also switched to stock), `MICB` (MEMS powered from 3.3 V),
  the `LINPUT2/3`/`RINPUT2/3` inputs (empty, −73 dBFS), a channel swap in I2S.
- **Diagnosis result (registers, 2026-09-26):** the whole signal goes through the **left** input PGA
  (`LINPUT1`): disabling the left PGA removes the sound, disabling the right one changes nothing;
  `DATSEL` moves the signal between channels as expected, i.e. I2S/LRCLK/driver are fine.
  On the board: **MIC1 (labeled RIGHT) → `LINPUT1`** (left channel); covering it mutes the sound;
  **MIC2 (labeled LEFT) doesn't reach the codec** on any input. The routing differs from the Waveshare
  schematic; MIC2 has an open circuit (the soldering looks intact). The −50 dBFS in the right channel is leakage inside
  the codec from the left one, not a microphone.
- **Set and saved:** `ADC Data Output Select` = `Left Data = Left ADC; Right Data = Left ADC`
  (`DATSEL=1`): the working microphone is recorded to both channels (mono duplicate), so recordings play from both speakers.
- Test scripts: `src/tools/micmeter.py` (L/R level on the ring + record/playback),
  `src/tools/micprobe.py` (step-by-step "which mic goes to which channel" test with color prompts).
  Checking all hardware at once: `src/tools/hwtest.py`.
- **PulseAudio** (`pulseaudio.socket`, a user service that starts on every ssh login) grabs the
  card → `aplay`/`arecord` via dmix/dsnoop get `Device or resource busy`, and on startup it
  resets `Speaker` to its own volume. Before working with audio:
  `systemctl --user stop pulseaudio.socket pulseaudio.service`.
- The volume is set to maximum and saved in `/etc/wm8960-soundcard/wm8960_asound.state`
  (the original is `.orig` next to it): `Speaker` 127 (+6 dB), `Speaker AC/DC` 5.
- The left channel has a strong noise floor in silence, −20…−35 dBFS with a ~100 Hz hum.
- The loop "1 kHz tone from the speakers → microphone" at `Speaker` 127 gives ~−7 dBFS in the working channel;
  it can serve as an automatic check of the capture path without a human.

Check:
```bash
aplay -l
aplay /usr/share/sounds/alsa/Front_Center.wav
arecord -d 3 -f cd -t wav /tmp/test.wav && aplay /tmp/test.wav
```

## Camera (Arducam 64 MP OwlSight, OV64A40)

Connected to the CSI connector (22-pin, the narrow end of the 15 → 22 pin ribbon). Added on 2027-01-01.

- The sensor is an **OV64A40** (I2C address `0x36` on the camera bus, chip id `56 64 41`), not the Sony sensor of the
  older "Arducam 64MP": the `arducam-64mp` overlay fails with `chip id mismatch`. The overlay in `config.txt` above
  is the one that works; `rotation=0` because the overlay's default of 180° shows the picture upside down with the
  board mounted the way its silkscreen reads. Backup of the old file: `/boot/firmware/config.txt.bak-camera`.
- Modes (`rpicam-hello --list-cameras`): 2312×1736 (binned, fast), 4624×3472 (16 MP, the whole field),
  8000×6000 (48 MP, a crop of about 87 % of each side), 9248×6944 (64 MP, the whole field).
- Autofocus has to be asked for: `--autofocus-mode auto --autofocus-on-capture` for a still,
  `--autofocus-mode continuous` for video. Without it the picture is blurred.
- Large stills need the preview forced small, or the buffers don't fit:
  `--viewfinder-mode 2312:1736 --viewfinder-width 1156 --viewfinder-height 868`.
- **64 MP doesn't fit next to the assistant**: the raw frame (~77 MB) and the processed one (~92 MB) must both be
  contiguous in the 256 MB CMA pool. With the assistant running the allocation fails; with it stopped it works
  sometimes (once at the first try, once at the fourth). 48 MP and 16 MP always work. Per pixel 64 MP is no sharper
  than 48 MP in room light; 16 MP is softer but cleaner. The project uses 16 MP stills and 1156×868 frames.
- `src/camera.py` keeps `rpicam-vid` running (MJPEG, 2 frames/s, into `/dev/shm`), which costs about 8 % of one
  core; a single `rpicam-still` would take 4 s per picture. The live mode does not start it at the moment.

## UPS-Lite battery (CW2015)

UPS-Lite V1.3 board with a CW2015 fuel gauge.

- Instructions: https://github.com/linshuqin329/UPS-Lite/blob/master/UPS-Lite_V1.3_CW2015/Instructions%20for%20UPS-Lite%20V1.3.pdf
- The board sits under the Pi and makes contact via **pogo pins** to the header solder joints: 5V, GND, SDA (pin 3), SCL (pin 5),
  GPIO4 (pin 7). The battery is **soldered on**, so it can't be disconnected (to power-cycle the CW2015).
- I2C1, address `0x62`. Registers: `0x00` VERSION (ours is `0x70`), `0x02` VCELL, `0x04` SOC, `0x0A` MODE.
  - Words are read via `read_word_data` and need a byte swap (`struct.unpack("<H", struct.pack(">H", raw))`).
  - VCELL: `raw * 0.305 / 1000` → volts (≈4.04 V on battery, ≈4.15 V while charging).
  - SOC: `raw / 256` → percent.
  - Quick-start: `write_word_data(0x62, 0x0A, 0x30)` on initialization.
- **GPIO4 = power-good**: `HIGH` means external power (micro-USB on the UPS) is connected, `LOW` means running on
  battery. Verified both ways, including back when `w1-gpio` was loaded on the same pin.
  **The pin must have no pull at all.** The UPS drives it only weakly, and either of the Pi's internal pulls wins:
  GPIO4 boots with a pull-up, which holds it high with the charger unplugged, and a pull-down holds it low with the
  charger plugged in (both seen on 2027-01-01 with `pinctrl set 4 pu|pd|pn` and `pinctrl get 4`; only `pn` follows
  the charger). The Rust knob requests the line with the bias disabled; `knob.py`, `hwtest.py` and `powerlog.py` set
  no pull and rely on whatever is there — after a cold boot that is the pull-up.
- The `w1-gpio` overlay (1-Wire, GPIO4 by default) was removed on 2026-09-27: with no sensors attached the kernel thread
  `w1_bus_master1` kept searching the bus at ~30% of one core and "found" phantom devices (`00-6c0000000000`,
  `00-ac0000000000`) on the power-good pin. The charger signal reads fine without it.
- Battery on 2026-09-26: ~95–97% in the morning; 85% (3.96 V, on battery) in the evening, after a reboot the gauge
  answered again with the board untouched.
- MODE `0x0A`: bits `0xC0` = sleep (readings freeze). `knob.py` wakes the gauge with `0x00` if it finds it asleep;
  it doesn't quick-start (`0x30`), which would throw away the gauge's learned estimate. `hwtest.py ups` does quick-start.
- Reads fail with `EIO` about 1 time in 3 even with the board sitting still: at 100 kHz in a strict rhythm (2 fails in
  every 5 reads 50 ms apart), at 10 kHz (`dtparam=i2c_arm_baudrate=10000`, tried 2026-09-26) just as often but scattered —
  a lower speed doesn't help, so it's left at the default 100 kHz. Likely electrical (supply noise). `knob.py` retries
  each read up to 5 times, 60 ms apart; that gets an answer every time (usually on the 1st–4th try).
- RaspiDR reads it in `src/knob.py` every `BATTERY_POLL_S` seconds and watches GPIO4 (pigpio callback, 50 ms glitch filter); see
  [architecture.md](architecture.md#encoder-knob-service).

⚠️ The main known issue is **the contact of the signal pogo pins**. Power still gets through (the Pi
runs on battery), but `0x62` isn't visible on the bus (`Errno 121 / EIO`, `i2cdetect` is empty). Software and
drivers have nothing to do with it; the fix is to reseat the board straight. If the UPS "disappears", first
reseat the board, and only then look into software. To check: jumper wires for SDA/SCL/GPIO4 to pins 3/5/7.

Check:
```bash
sudo /usr/sbin/i2cdetect -y 1          # should show UU at 0x1a and 62 at 0x62
sudo /usr/sbin/i2cget -y 1 0x62 0x04 w # SOC (bytes swapped)
pinctrl get 4                          # hi = charger connected
```

History: until 2025-09-30 there was a Waveshare UPS HAT (C) based on the INA219 (`0x43`); a deleted
`INA219.py` from it remains in git — it has nothing to do with the current hardware.

## NeoPixel ring (RGB LED)

- 7 WS2812B LEDs, color order **GRB**, DIN → GPIO10 (MOSI, pin 19), power 5V/GND (pins 4/6).
- The `adafruit-circuitpython-neopixel` library (+ `Adafruit-Blinka`) outputs via SPI,
  so `dtparam=spi=on` is required, and **sudo is not needed**.
- Working parameters: `neopixel.NeoPixel(board.D10, 7, brightness=0.2, auto_write=True, pixel_order=neopixel.GRB)`.
- Earlier attempts used GPIO14, GPIO12 and `pigpio`/`rpi_ws281x`; we settled on SPI MOSI.
- Turn it off when done: `pixels.fill((0, 0, 0)); pixels.deinit()`.
- Under the library `rpi_ws281x` writes to `/dev/spidev0.0`: 2.4 MHz, each LED bit as three SPI bits (`110` / `100`),
  G, R, B, MSB first. The Rust knob (`crates/knob/src/ws2812.rs`) makes the same stream itself; its transfer is kept
  over 96 bytes, where the Pi's SPI driver switches to DMA and clocks it out without gaps.
- **GPIO10 must be in ALT0 (SPI0 MOSI), and it doesn't stay there by itself.** The SPI driver sets it once at boot;
  NeoPixel takes the pin as a plain GPIO and can leave it an output when its process dies — after that writes to
  spidev still succeed and the ring stays dark. `pinctrl get 10` shows it (`a0` is right, `op` is not), `pinctrl set
  10 a0` fixes it by hand. `rpi_ws281x` sets ALT0 on every start; the Rust knob checks it before every frame
  (through `/dev/gpiomem`) and says so in the log when it had to fix it.

## Rotary encoder with button

- A = GPIO27 (pin 13), B = GPIO22 (pin 15), button = GPIO23 (pin 16), VCC = 3.3V (pin 17), GND (pin 14).
- All three inputs use the internal `PUD_UP` pull-up; the button is active-low.
- Driven via `pigpiod` (callback on `EITHER_EDGE`), glitch filter **100 µs** on all three pins.
- Decoding (from `rotary_encoder.py`): `(A<<1)|B` states accumulate in a buffer and are processed only
  on return to the stable `11`; direction is determined by the pair (previous unique state, current):
  `0001/0111/1110/1000` → CCW, `0010/1011/1101/0100` → CW. One click = one step.
  `pulses_per_rotation=80` is a nominal value for converting to degrees.
- The button watchdog is disabled by default (`watchdog_ms=0`).
- RaspiDR: `src/knob.py` decodes with a quadrature table (±1 per edge, 4 edges = one detent) and polls the button
  every 20 ms (two low reads = pressed); see [architecture.md](architecture.md#encoder-knob-service).
- The Rust knob takes the same pins from the kernel instead (`/dev/gpiochip0`, both edges, pull-ups; the user is in
  the `gpio` group, no root): the process sleeps until an edge arrives, stamped with the monotonic clock. The contacts
  bounce — about 10 edges per detent instead of 4 — but a bounce walks one edge forth and back in the same quadrature
  table and cancels out, so A/B need no debounce (42 detents counted the same by both services side by side); the
  button gets 10 ms from the kernel. `bin/raspidr-knob probe` prints steps and presses as they come.

## pigpiod

- Service with the override `/etc/systemd/system/pigpiod.service.d/override.conf`:
  ```
  ExecStart=/usr/bin/pigpiod -t 0 -s 10 -x 0x08C00010
  ```
  - `-t 0`: PWM as the clock source, so it **doesn't conflict with I2S audio** (with `-t 1` the audio broke).
  - `-s 10`: sample rate 10 µs.
  - `-x 0x08C00010`: mask of the GPIOs pigpio is **allowed** to touch: 4, 22, 23, 27. This is a restriction
    for pigpio, not protection of the pin from the kernel (while `w1-gpio` was loaded, it held GPIO4 in the kernel too).
- The `RotaryEncoder` and `UPS` classes crash if `pigpiod` isn't running.
- Only the Python knob and `tools/hwtest.py` need it. With `RASPIDR_KNOB=rust`, `raspidr.sh` stops and disables it
  (it costs ~5% of a core just sampling the pins); start it by hand for `hwtest.py`: `sudo systemctl start pigpiod`.

## Software from the old project

The previous code for this hardware lives on the Pi in `~/sharm/client/pizero2w/`.

| File | What it does |
|---|---|
| `rotary_encoder.py` | `RotaryEncoder` class, callbacks `set_rotation_callback(dir, pos, deg, rot)`, `set_button_callback(level, tick)` |
| `ups.py` | `UPS` class (context manager, optional background thread), events `on_battery_change`, `on_power_change`, `on_low_battery` |
| `wake_word_detector.py` | `WakeWordDetector`: Picovoice Porcupine + PyAudio, `.ppn` next to the script |
| `test_ai.py` | integration: wake word `hey-pee-dar` → sound `sounds/hello_*.wav` + blue flash; `hey-pipi` or the button → radio via `mpv`; encoder → volume |
| `test_ups.py`, `test_ups_events.py`, `test_encoder.py`, `test_neopixel.py` | manual hardware smoke tests |
| `firstboot.sh` | initial setup of a clean image (config.txt, packages, pigpiod override, WM8960 driver, reboot) |

Picovoice is historical context only and must not be considered for current RaspiDR work. They rejected the free trial
request, and even a paid evaluation is not self-service: it requires a contact form and approval through their sales team.
This makes test and production keys too difficult to obtain and the service unsuitable as a project dependency.

Python packages in `~/venv`: `adafruit-circuitpython-neopixel`, `Adafruit-Blinka`, `pigpio`, `smbus2`
(+ system `smbus`), `pvporcupine 3.0.5`, `PyAudio`, `RPi.GPIO`/`rpi-lgpio`, `rpi-ws281x`.

The old code launched audio subprocesses (`aplay`, `mpv`) with `XDG_RUNTIME_DIR=/tmp/xdg_runtime`.

## Triki BLE token

A Żabka Triki bottle cap (nRF52810 + LSM6DSL, firmware `3.2.1-A`) used as a wireless knob by `src/triki.py`. Community
notes: [Flopsstuff/triki](https://github.com/Flopsstuff/triki), [TrikiEmu](https://github.com/Kubixpro1/TrikiEmu)
(the Żappka app's traffic), [TrikiMute](https://github.com/tweetgeek/TrikiMute) (sleep timing). What we checked on ours:

- **Advertising:** `Triki <serial>`, random static address, ADV_IND ~16/s, the payload never changes (manufacturer
  data `a00a`). No pairing, the link is open.
- **GATT:** Nordic UART Service — RX `6e400002-…` (commands), TX `6e400003-…` (notify), `6e400004-…` (bit 0 = LED);
  Battery `0x2A19`; Device Information with only the firmware revision.
- **IMU stream:** write `20 10 00 D0 07 <rate LE16> 03` to RX (±16 g, ±2000 °/s, 26/52/104/208/416 Hz) → answer
  `21 00 00 00 00`, then 14-byte frames `22 <button> gx gy gz ax ay az` (int16 LE; /14.286 = °/s, /2048 = g),
  cut across notifications at will. Byte 1 = the button (00/01, 4 frames per quick press; the LED doesn't blink on
  presses while connected). `20 00 00 00 00 00 00` stops the stream — and then presses aren't reported either.
- **Axes:** +Z out of the PCB (the «Ż» side), −Z out of the metal cap; at rest the sky-facing axis reads +1 g. The gyro
  zero offset of ours is ~(2.0, −4.4, −0.3) °/s.
- **Other opcodes** belong to the Żappka app's session authentication (`0a`/`09` + a random id, answered with a
  device key). Bare `0a`, `42`, `44` reset the token (`42` also leaves the LED on), `46` does nothing; none of them
  makes it sleep. There's no known sleep or power-off command.
- **Sleep:** it advertises ~180 s (measured 172–180 s) after a button press or a disconnect, then sleeps; a press
  while advertising restarts the timer (disconnect 14:27:09, press ~14:28:30, gone 14:31:31). Connected, it never sleeps.
- **Pi Bluetooth:** a process killed mid-session leaves BlueZ holding the link — the token stays awake and invisible
  (`bluetoothctl disconnect <addr>`; `triki.py` drops such links on start). The Broadcom controller stops delivering
  advertising reports a few seconds into a continuous LE scan — from all devices at once, although the scan stays on
  (`btmon`: interval = window = 11.25 ms, no duplicate filter); only disabling and re-enabling the scan revives it,
  which BlueZ does every 10.24 s (the kernel's LE discovery timeout) → dead zones of up to 9 s. Scanning 0.2 s every
  second never hits it: 88 windows, none empty; the token is caught within ≤1 s in 95% of the windows.

## Gotchas and observations

- `i2cdetect`/`i2cget` live in `/usr/sbin`; a regular user over ssh doesn't have them in `PATH`,
  so call `sudo /usr/sbin/i2cdetect`.
- A Python I2C scan via `read_byte` doesn't see devices claimed by a driver (`0x1a`) and can't tell
  them apart from an empty address; `i2cdetect` is more reliable.
- `dmesg` shows constant Wi-Fi errors (`brcmfmac ... timeout`, `mmc1: Controller never released inhibit
  bit(s)`, `scan error -110`): SDIO to the Wi-Fi chip is unstable. The connection stays up, but ssh
  may hang.
- Now and then the Wi-Fi firmware fails to load at boot (`brcmfmac: brcmf_sdio_verifymemory: Downloaded RAM image is
  corrupted`, `dongle nvram file download failed`): there is no `wlan0` for the whole boot, the wake word still
  works, but STT fails with `Temporary failure in name resolution`. Seen on 2026-09-28 after two zero-length boots in a
  row, with the battery at ~2% on the charger. The `raspidr-wifi-guard` unit (`src/tools/wifi_guard.sh`) handles it:
  no `wlan0` 45 s after start → reload `brcmfmac`, still none after 30 s → reboot (at most once an hour).
- Power is stable: `vcgencmd get_throttled` = `0x0` both on battery and on the charger.
- Idle temperature ~47 °C.
