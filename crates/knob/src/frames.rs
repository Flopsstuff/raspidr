//! What the ring shows: the frame functions of src/leds.py, ported operation for operation so the colors come
//! out byte-identical (tests/golden/frames.txt is generated from leds.py and checked here).
//!
//! A frame is the 6 outer LEDs; LED 0 of the ring (the center) is handled by `ring::Ring`.

use std::f64::consts::PI;

pub type Rgb = (u8, u8, u8);
pub type Outer = [Rgb; 6];

pub const OFF: Rgb = (0, 0, 0);
const VOLUME_HOLD_S: f64 = 1.5;
const BATTERY_HOLD_S: f64 = 2.5;
/// From LED 0 around both sides to the opposite one.
const FILL_ORDER: [&[usize]; 4] = [&[0], &[1, 5], &[2, 4], &[3]];

/// Python's `%` for a positive divisor: the result is never negative.
fn pymod(a: f64, b: f64) -> f64 {
    a.rem_euclid(b)
}

fn clip(x: f64) -> f64 {
    0f64.max(1f64.min(x))
}

/// `colorsys.hsv_to_rgb` + `int(c * 255)`, with `h` wrapped and `v` clipped as leds._rgb does.
fn hsv(h: f64, s: f64, v: f64) -> Rgb {
    let (h, v) = (pymod(h, 1.0), clip(v));
    let (r, g, b) = if s == 0.0 {
        (v, v, v)
    } else {
        let i = (h * 6.0) as i64;
        let f = h * 6.0 - i as f64;
        let p = v * (1.0 - s);
        let q = v * (1.0 - s * f);
        let t = v * (1.0 - s * (1.0 - f));
        match i % 6 {
            0 => (v, t, p),
            1 => (q, v, p),
            2 => (p, v, t),
            3 => (p, q, v),
            4 => (t, p, v),
            _ => (v, p, q),
        }
    };
    ((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

/// Brightness fades over `tail` positions behind the "head".
fn comet(head: f64, tail: f64, color_at: impl Fn(usize, f64) -> Rgb) -> Outer {
    std::array::from_fn(|i| {
        let behind = pymod(head - i as f64, 6.0);
        color_at(i, 0f64.max(1.0 - behind / tail))
    })
}

/// The frame of a ring mode, `t` seconds after it was switched on.
pub fn mode(mode: &str, t: f64) -> Outer {
    match mode {
        "greet" => comet(pymod(t * 3.0 * 6.0, 6.0), 2.0, |_, v| hsv(0.0, 0.0, v)),
        "listen" => {
            let hue = t * 0.3;
            comet(pymod(t * 2.5 * 6.0, 6.0), 3.0, |i, v| hsv(hue + i as f64 * 0.06, 1.0, v))
        }
        "think" => {
            let v = 0.2 + 0.8 * (0.5 - 0.5 * (2.0 * PI * t / 1.6).cos());
            [hsv(0.09, 1.0, v); 6]
        }
        "think_long" => comet(pymod(t * 0.7 * 6.0, 6.0), 2.5, |_, v| hsv(0.09, 1.0, v)),
        "speak" => {
            let (a, b) = (pymod(t * 1.2 * 6.0, 6.0), pymod(-t * 1.2 * 6.0, 6.0));
            std::array::from_fn(|i| {
                let (da, db) = ((i as f64 - a).abs(), (i as f64 - b).abs());
                let d = da.min(6.0 - da).min(db.min(6.0 - db));
                hsv(0.62, 1.0, 0.12f64.max(1.0 - d / 1.5))
            })
        }
        "error" => {
            let on = t < 0.9 && (t / 0.15) as i64 % 2 == 0;
            [if on { (255, 0, 0) } else { OFF }; 6]
        }
        _ => [OFF; 6],
    }
}

/// The ring lights warm red, then the LEDs go out one by one backwards. None when done (0.9 s).
pub fn wake_off(t: f64) -> Option<Outer> {
    if t >= 0.9 {
        return None;
    }
    Some(std::array::from_fn(|i| hsv(0.01, 1.0, clip(t / 0.1) * clip((0.3 + (5 - i) as f64 * 0.1 - t) / 0.1))))
}

/// The LEDs light up one by one forward, the full ring holds and fades. None when done (1.0 s).
pub fn wake_on(t: f64) -> Option<Outer> {
    if t >= 1.0 {
        return None;
    }
    let fade = clip((1.0 - t) / 0.4);
    Some(std::array::from_fn(|i| hsv(0.5, 0.35, clip((t - i as f64 * 0.08) / 0.08) * fade)))
}

/// The volume bar for `level` in 1..=levels, `t` seconds after the last step; the edge LED blinks twice when the
/// knob hit the limit (`bump`). None after the hold and the fade-out.
pub fn volume(level: usize, levels: usize, t: f64, bump: bool) -> Option<Outer> {
    let end = VOLUME_HOLD_S + 0.4;
    if t >= end {
        return None;
    }
    let fade = clip((end - t) / 0.4);
    let per = levels as f64 / 6.0;
    let mut out: Outer = std::array::from_fn(|i| {
        let v = clip(level as f64 / per - i as f64);
        hsv(0.33 - 0.21 * i as f64 / 5.0, 1.0, v * v * fade)
    });
    if bump && t < 0.4 && (t / 0.1) as i64 % 2 == 0 {
        out[((level as f64 / per).ceil() as usize).saturating_sub(1)] = OFF;
    }
    Some(out)
}

/// The charge bar for `soc` 0..100, red (empty) → green (full). None after the hold and the fade-out.
pub fn battery(soc: f64, t: f64) -> Option<Outer> {
    let end = BATTERY_HOLD_S + 0.4;
    if t >= end {
        return None;
    }
    let fade = clip((end - t) / 0.4) * clip(t / 0.15);
    let hue = 0.33 * clip(soc / 100.0);
    Some(std::array::from_fn(|i| {
        let v = clip(soc / 100.0 * 6.0 - i as f64);
        hsv(hue, 1.0, v * v * fade)
    }))
}

/// Charger plugged in: green fills the ring group by group; unplugged: a full amber ring drains group by group.
/// None when done (1.2 s).
pub fn power(plugged: bool, t: f64) -> Option<Outer> {
    if t >= 1.2 {
        return None;
    }
    let step = 0.12;
    let mut out = [OFF; 6];
    for (k, group) in FILL_ORDER.iter().enumerate() {
        let v = if plugged {
            clip((t - k as f64 * step) / step) * clip((1.2 - t) / 0.4)
        } else {
            clip(t / 0.1) * clip((0.3 + (FILL_ORDER.len() - 1 - k) as f64 * step + step - t) / step)
        };
        for &i in group.iter() {
            out[i] = hsv(if plugged { 0.33 } else { 0.08 }, 1.0, v);
        }
    }
    Some(out)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// `r,g,b r,g,b …` as the golden files write a frame.
    pub fn parse_pixels(text: &str) -> Vec<Rgb> {
        text.split_whitespace()
            .map(|p| {
                let c: Vec<u8> = p.split(',').map(|c| c.parse().unwrap()).collect();
                (c[0], c[1], c[2])
            })
            .collect()
    }

    #[test]
    fn frames_match_leds_py() {
        let golden = include_str!("../tests/golden/frames.txt");
        let mut checked = 0;
        for line in golden.lines() {
            let (call, pixels) = line.split_once(" | ").unwrap();
            let a: Vec<&str> = call.split(' ').collect();
            let t: f64 = a[a.len() - 1].parse().unwrap();
            let got = match a[0] {
                "mode" => Some(mode(a[1], t)),
                "wake_off" => wake_off(t),
                "wake_on" => wake_on(t),
                "volume" => volume(a[1].parse().unwrap(), a[2].parse().unwrap(), t, a[3] == "1"),
                "battery" => battery(a[1].parse().unwrap(), t),
                "power" => power(a[1] == "1", t),
                other => panic!("unknown golden line: {other}"),
            };
            let want = (pixels != "-").then(|| parse_pixels(pixels));
            assert_eq!(got.map(|f| f.to_vec()), want, "{call}");
            checked += 1;
        }
        assert!(checked > 1400, "the golden file is short: {checked} lines");
    }
}
