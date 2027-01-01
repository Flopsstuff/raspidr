//! CW2015 fuel gauge on the UPS-Lite (I2C1, 0x62). Single reads fail often (EIO in a regular ~0.25 s rhythm,
//! likely I2C clock stretching), so each read is retried.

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

    /// → (percent, volts), or None when the gauge doesn't answer.
    pub async fn read(&mut self) -> Option<(f64, f64)> {
        let mut last = None;
        for attempt in 0..TRIES {
            if attempt > 0 {
                tokio::time::sleep(RETRY).await;
            }
            match self.read_once() {
                Ok((soc, volts)) => {
                    if self.ok != Some(true) {
                        log!("[BAT] charge {soc:.0}%, {volts:.2} V");
                    }
                    self.ok = Some(true);
                    return Some((soc, volts));
                }
                Err(e) => last = Some(e),
            }
        }
        if self.ok != Some(false) {
            let err = last.map(|e| e.to_string()).unwrap_or_default();
            log!("[BAT] the UPS doesn't answer ({TRIES} tries: {err}) — check the UPS board (pogo pins)");
        }
        self.ok = Some(false);
        None
    }
}
