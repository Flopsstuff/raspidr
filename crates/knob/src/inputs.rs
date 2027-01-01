//! Pure decoders: pin edges in, knob gestures out. No I/O and no clock of their own — every call gets the time of
//! the edge (monotonic nanoseconds, as the kernel stamps it), so the same code runs in unit tests on the Mac.

pub const EDGES_PER_STEP: i32 = 4; // one detent = a full quadrature cycle
pub const LONG_PRESS_NS: u64 = 800_000_000;
pub const DOUBLE_CLICK_NS: u64 = 400_000_000;

/// `(prev << 2) | cur` with state = `(A << 1) | B` → ±1 per valid edge, 0 for no move or an impossible jump.
const QUAD: [i8; 16] = [0, 1, -1, 0, -1, 0, 0, 1, 1, 0, 0, -1, 0, -1, 1, 0];

/// Rotary encoder. A bouncing contact walks one edge forth and back, so bounce cancels out by itself —
/// the lines need no debounce (measured: ~10 edges per detent instead of 4, and not a step lost).
pub struct Quadrature {
    state: u8,
    acc: i32,
}

impl Quadrature {
    pub fn new(a: bool, b: bool) -> Self {
        Self { state: ((a as u8) << 1) | b as u8, acc: 0 }
    }

    /// An edge on A (`is_a`) or B to the level `high` → the detent it completed: -1, 0 or +1.
    pub fn edge(&mut self, is_a: bool, high: bool) -> i32 {
        let cur = if is_a { ((high as u8) << 1) | (self.state & 1) } else { (self.state & 2) | high as u8 };
        self.acc += QUAD[((self.state << 2) | cur) as usize] as i32;
        self.state = cur;
        if self.acc.abs() >= EDGES_PER_STEP {
            let d = self.acc.signum();
            self.acc -= d * EDGES_PER_STEP;
            return d;
        }
        0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gesture {
    /// Short press, reported on release.
    Press,
    /// A second short press released within DOUBLE_CLICK_NS of the first one's release (which was a `Press`).
    Double,
    /// Held for LONG_PRESS_NS; reported while still held, the release then says nothing.
    Long,
}

/// The encoder's button. Feed it debounced edges; between edges the caller sleeps until `deadline()` (if any)
/// and then calls `timeout()` — that is the only timer, and it exists only while the button is held.
#[derive(Default)]
pub struct Button {
    down_at: Option<u64>,
    fired: bool,
    last_click: Option<u64>,
}

impl Button {
    pub fn is_down(&self) -> bool {
        self.down_at.is_some()
    }

    pub fn edge(&mut self, down: bool, t: u64) -> Option<Gesture> {
        if down {
            if self.down_at.is_none() {
                self.down_at = Some(t);
                self.fired = false;
            }
            return None;
        }
        let down_at = self.down_at.take()?;
        if self.fired {
            return None;
        }
        if t.saturating_sub(down_at) >= LONG_PRESS_NS {
            return Some(Gesture::Long); // the release got here before the timer did
        }
        if self.last_click.take().is_some_and(|last| t.saturating_sub(last) <= DOUBLE_CLICK_NS) {
            return Some(Gesture::Double);
        }
        self.last_click = Some(t);
        Some(Gesture::Press)
    }

    /// When to call `timeout()` if no edge comes first.
    pub fn deadline(&self) -> Option<u64> {
        self.down_at.filter(|_| !self.fired).map(|t| t + LONG_PRESS_NS)
    }

    pub fn timeout(&mut self, now: u64) -> Option<Gesture> {
        if self.deadline().is_some_and(|d| now >= d) {
            self.fired = true;
            return Some(Gesture::Long);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// One detent clockwise: 11 → 10 → 00 → 01 → 11 as (is_a, level) edges.
    const CW: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

    #[test]
    fn a_detent_is_four_edges() {
        let mut q = Quadrature::new(true, true);
        let steps: Vec<i32> = CW.iter().map(|&(a, h)| q.edge(a, h)).collect();
        assert_eq!(steps, [0, 0, 0, 1]);
        let back: Vec<i32> = CW.iter().rev().map(|&(a, h)| q.edge(a, !h)).collect();
        assert_eq!(back, [0, 0, 0, -1]);
    }

    #[test]
    fn bounce_cancels_out() {
        let mut q = Quadrature::new(true, true);
        let mut total = 0;
        for &(a, h) in &CW {
            for level in [h, !h, h, !h, h] {
                total += q.edge(a, level); // every contact chatters twice before it settles
            }
        }
        assert_eq!(total, 1);
    }

    #[test]
    fn press_then_double() {
        let mut b = Button::default();
        assert_eq!(b.edge(true, 0), None);
        assert_eq!(b.deadline(), Some(LONG_PRESS_NS));
        assert_eq!(b.edge(false, 100 * MS), Some(Gesture::Press));
        assert_eq!(b.deadline(), None);
        b.edge(true, 250 * MS);
        assert_eq!(b.edge(false, 350 * MS), Some(Gesture::Double));
        b.edge(true, 500 * MS); // a third click right after starts over
        assert_eq!(b.edge(false, 600 * MS), Some(Gesture::Press));
    }

    #[test]
    fn slow_second_click_is_a_new_press() {
        let mut b = Button::default();
        b.edge(true, 0);
        b.edge(false, 100 * MS);
        b.edge(true, 450 * MS);
        assert_eq!(b.edge(false, 501 * MS), Some(Gesture::Press));
    }

    #[test]
    fn long_press_fires_while_held_and_release_is_silent() {
        let mut b = Button::default();
        b.edge(true, 0);
        assert_eq!(b.timeout(799 * MS), None);
        assert_eq!(b.timeout(800 * MS), Some(Gesture::Long));
        assert_eq!(b.deadline(), None);
        assert_eq!(b.edge(false, 2000 * MS), None);
        b.edge(true, 2100 * MS); // and it doesn't count as the first click of a double
        assert_eq!(b.edge(false, 2200 * MS), Some(Gesture::Press));
    }

    #[test]
    fn late_release_is_still_a_long_press() {
        let mut b = Button::default();
        b.edge(true, 0);
        assert_eq!(b.edge(false, 900 * MS), Some(Gesture::Long));
    }
}
