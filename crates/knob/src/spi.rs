//! The ring on the Pi: DIN on GPIO10 (SPI0 MOSI), written through /dev/spidev0.0 — no root, no DMA tricks.
//!
//! The pin is only MOSI while its function select says ALT0. The SPI driver sets that once at boot, and anything
//! that later takes GPIO10 as a plain GPIO (Adafruit's NeoPixel in knob.py / wakeword.py / hwtest.py does, and
//! leaves it an output when it exits) silently unplugs the ring: writes still succeed, the LEDs stay dark.
//! rpi_ws281x puts ALT0 back on every start; so do we — before every frame, it is one register read.

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

use spidev::{SpiModeFlags, Spidev, SpidevOptions};

use crate::log;
use crate::ring::{Frame, Output};
use crate::ws2812::{self, BRIGHTNESS, SPI_HZ};

const DEVICE: &str = "/dev/spidev0.0";
const GPIOMEM: &str = "/dev/gpiomem"; // the GPIO register block, open to the gpio group
const GPFSEL1: usize = 1; // function select of GPIO10..19, 3 bits per pin; GPIO10 is bits 0..2
const FSEL_MASK: u32 = 0b111;
const FSEL_ALT0: u32 = 0b100; // GPIO10 → SPI0_MOSI

/// The GPIO registers, mapped to keep GPIO10 routed to the SPI controller.
struct PinMux {
    regs: *mut u32,
}

// SAFETY: the mapping is owned by this value alone and only touched through &self on the ring task.
unsafe impl Send for PinMux {}

impl PinMux {
    fn open() -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).custom_flags(libc::O_SYNC).open(GPIOMEM)?;
        // SAFETY: a fresh shared mapping of one page of the device; checked for MAP_FAILED below.
        let map = unsafe {
            libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, file.as_raw_fd(), 0)
        };
        if map == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { regs: map.cast() })
    }

    /// Makes GPIO10 SPI0 MOSI. True when it was something else.
    fn mosi_to_spi(&self) -> bool {
        // SAFETY: GPFSEL1 is inside the mapped page; volatile because it is a hardware register.
        unsafe {
            let fsel = self.regs.add(GPFSEL1);
            let value = fsel.read_volatile();
            if value & FSEL_MASK == FSEL_ALT0 {
                return false;
            }
            fsel.write_volatile((value & !FSEL_MASK) | FSEL_ALT0);
            true
        }
    }
}

impl Drop for PinMux {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what open() mapped.
        unsafe { libc::munmap(self.regs.cast(), 4096) };
    }
}

pub struct SpiRing {
    dev: Spidev,
    mux: Option<PinMux>,
    buf: Vec<u8>,
    failed: bool,
}

impl SpiRing {
    pub fn open() -> io::Result<Self> {
        let mut dev = Spidev::open(DEVICE)?;
        dev.configure(&SpidevOptions::new().bits_per_word(8).max_speed_hz(SPI_HZ).mode(SpiModeFlags::SPI_MODE_0).build())?;
        let mux = match PinMux::open() {
            Ok(mux) => Some(mux),
            Err(e) => {
                log!("[LED] no {GPIOMEM} ({e}) — can't bring GPIO10 back to SPI if something else takes it");
                None
            }
        };
        Ok(Self { dev, mux, buf: Vec::with_capacity(256), failed: false })
    }
}

impl Output for SpiRing {
    fn show(&mut self, frame: &Frame) {
        if self.mux.as_ref().is_some_and(PinMux::mosi_to_spi) {
            log!("[LED] GPIO10 was not SPI MOSI (something else drove the ring) — switched it back");
        }
        ws2812::encode(frame, BRIGHTNESS, &mut self.buf);
        match self.dev.write_all(&self.buf) {
            Ok(()) => self.failed = false,
            Err(e) if !self.failed => {
                self.failed = true; // say it once, keep trying quietly
                log!("[LED] can't write to the ring: {e}");
            }
            Err(_) => {}
        }
    }
}
