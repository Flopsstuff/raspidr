//! CW2015 fuel gauge on the UPS-Lite (I2C1, 0x62). Single reads fail often (EIO in a regular ~0.25 s rhythm,
//! likely I2C clock stretching), so each read is retried. Now and then a whole burst of retries fails — always
//! right when the charger is plugged in or pulled out, sometimes without a reason — and the next burst a few
//! seconds later gets through, so a read is several bursts before the gauge counts as not answering.

use std::time::Duration;

use i2cdev::core::I2CDevice;
use i2cdev::linux::{LinuxI2CDevice, LinuxI2CError};

use crate::log;

const BUS: &str = "/dev/i2c-1";
const CW2015: u16 = 0x62;
const REG_VCELL: u8 = 0x02;
const REG_SOC: u8 = 0x04;
const REG_MODE: u8 = 0x0A;
const TRIES: u32 = 5;
const RETRY: Duration = Duration::from_millis(60); // the gauge drops ~1 read in 3; a retry gets through
const BURSTS: u32 = 4;
const BURST_GAP: Duration = Duration::from_secs(3);

pub struct Gauge {
    dev: Option<LinuxI2CDevice>,
    /// None — not read yet, Some(false) — the last read failed (and that was logged).
    ok: Option<bool>,
}

impl Gauge {
    pub fn new() -> Self {
        Self { dev: None, ok: None }
    }

    /// The gauge is big-endian, SMBus words are little-endian.
    fn word(dev: &mut LinuxI2CDevice, reg: u8) -> Result<u16, LinuxI2CError> {
        Ok(dev.smbus_read_word_data(reg)?.swap_bytes())
    }

    fn read_once(&mut self) -> Result<(f64, f64), LinuxI2CError> {
        if self.dev.is_none() {
            self.dev = Some(LinuxI2CDevice::new(BUS, CW2015)?);
        }
        let first = self.ok.is_none();
        let dev = self.dev.as_mut().expect("opened above");
        if first && dev.smbus_read_byte_data(REG_MODE)? & 0xC0 != 0 {
            dev.smbus_write_byte_data(REG_MODE, 0x00)?; // asleep → wake (no quick-start: keeps its estimate)
        }
        let soc = (Self::word(dev, REG_SOC)? as f64 / 256.0).min(100.0);
        let volts = Self::word(dev, REG_VCELL)? as f64 * 0.305 / 1000.0;
        Ok((soc, volts))
    }

    /// TRIES reads RETRY apart; the error of the last one when none got through.
    async fn burst(&mut self) -> Result<(f64, f64), LinuxI2CError> {
        let mut attempt = 1;
        loop {
            match self.read_once() {
                Err(_) if attempt < TRIES => {
                    attempt += 1;
                    tokio::time::sleep(RETRY).await;
                }
                result => return result,
            }
        }
    }

    /// → (percent, volts), or None when the gauge doesn't answer (up to ~10 s later).
    pub async fn read(&mut self) -> Option<(f64, f64)> {
        let mut last = String::new();
        for burst in 0..BURSTS {
            if burst > 0 {
                tokio::time::sleep(BURST_GAP).await;
            }
            match self.burst().await {
                Ok((soc, volts)) => {
                    if self.ok != Some(true) {
                        log!("[BAT] charge {soc:.0}%, {volts:.2} V");
                    }
                    self.ok = Some(true);
                    return Some((soc, volts));
                }
                Err(e) => last = e.to_string(),
            }
        }
        if self.ok != Some(false) {
            let span = (BURSTS - 1) * BURST_GAP.as_secs() as u32;
            log!("[BAT] the UPS doesn't answer ({BURSTS} × {TRIES} tries over {span} s: {last}) — check the UPS board (pogo pins)");
        }
        self.ok = Some(false);
        None
    }
}
