//! WS2812B bits as an SPI byte stream — what rpi_ws281x does for GPIO10 under Adafruit's NeoPixel, so the ring
//! sees the same waveform as with src/leds.py: 2.4 MHz, every LED bit is three SPI bits (1 → 110, 0 → 100),
//! colors in G, R, B order, MSB first, then the line held low to latch.

use crate::frames::Rgb;

pub const SPI_HZ: u32 = 2_400_000;
/// leds.Ring's default: the ring sits behind a thin diffuser, full brightness would be a flashlight.
pub const BRIGHTNESS: f64 = 0.06;
/// Low for 100 bytes = 333 µs: above the 280 µs the newer WS2812B need to latch. It also keeps the transfer over
/// 96 bytes, where the Pi's SPI driver switches to DMA and clocks the bytes out without gaps.
const RESET_BYTES: usize = 100;

fn push_byte(out: &mut Vec<u8>, value: u8) {
    let mut bits = 0u32;
    for bit in (0..8).rev() {
        bits = (bits << 3) | if value >> bit & 1 == 1 { 0b110 } else { 0b100 };
    }
    out.extend_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8, bits as u8]);
}

/// The SPI bytes that show `frame` at `brightness` (0..1, scaled as NeoPixel does: `int(c * brightness)`).
pub fn encode(frame: &[Rgb], brightness: f64, out: &mut Vec<u8>) {
    out.clear();
    out.push(0); // the line is low before the first bit, whatever it idled at
    let dim = |c: u8| (c as f64 * brightness) as u8;
    for &(r, g, b) in frame {
        for c in [g, r, b] {
            push_byte(out, dim(c));
        }
    }
    out.resize(out.len() + RESET_BYTES, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_become_spi_symbols() {
        let mut out = Vec::new();
        encode(&[(0, 255, 0b1010_0000)], 1.0, &mut out);
        assert_eq!(out.len(), 1 + 9 + RESET_BYTES);
        assert_eq!(out[0], 0);
        assert_eq!(out[1..4], [0xDB, 0x6D, 0xB6], "G = 255: 110 × 8");
        assert_eq!(out[4..7], [0x92, 0x49, 0x24], "R = 0: 100 × 8");
        assert_eq!(out[7..10], [0b1101_0011, 0b0100_1001, 0b0010_0100], "B = 1010 0000");
        assert!(out[10..].iter().all(|&b| b == 0));
    }

    #[test]
    fn brightness_truncates_like_neopixel() {
        let (mut dim, mut direct) = (Vec::new(), Vec::new());
        encode(&[(255, 160, 16)], BRIGHTNESS, &mut dim);
        encode(&[(15, 9, 0)], 1.0, &mut direct); // int(255 * 0.06), int(160 * 0.06), int(16 * 0.06)
        assert_eq!(dim, direct);
    }

    #[test]
    fn the_ring_is_one_dma_transfer() {
        let mut out = Vec::new();
        encode(&[(0, 0, 0); 7], BRIGHTNESS, &mut out);
        assert!(out.len() >= 96 && out.len() <= 4096, "{} bytes", out.len());
    }
}
