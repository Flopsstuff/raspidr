//! The detector: a frame of sound in, "the wake phrase was said" out.  The same steps as the idle branch of the
//! microphone loop in src/assistant.py: the gate on quiet, the features, the classifier over the last embeddings,
//! and a score at or over the threshold for `patience` frames in a row.

use std::collections::VecDeque;

use tract_onnx::prelude::TractResult;

use crate::features::{Features, EMBEDDING};
use crate::gate::Gate;
use crate::mlp::Mlp;

/// Frames without a second firing after one: two seconds, the phrase and its tail.
const COOLDOWN: usize = 25;

/// Counts frames over the threshold.
pub struct Trigger {
    threshold: f32,
    patience: usize,
    streak: usize,
    resting: usize,
}

impl Trigger {
    pub fn new(threshold: f32, patience: usize) -> Self {
        Self { threshold, patience: patience.max(1), streak: 0, resting: 0 }
    }

    /// `score`: of this frame, None when the gate let nothing through.  True — the phrase was said.
    pub fn step(&mut self, score: Option<f32>) -> bool {
        if self.resting > 0 {
            self.resting -= 1;
            self.streak = 0;
            return false;
        }
        self.streak = if score.is_some_and(|score| score >= self.threshold) { self.streak + 1 } else { 0 };
        if self.streak < self.patience {
            return false;
        }
        self.streak = 0;
        self.resting = COOLDOWN;
        true
    }
}

pub struct Heard {
    /// None: the gate was closed, or there are not enough embeddings for the classifier yet.
    pub score: Option<f32>,
    pub fired: bool,
}

pub struct Detector {
    gate: Option<Gate>,
    features: Features,
    model: Mlp,
    trigger: Trigger,
    /// The newest embeddings, as many as the classifier looks at.
    window: VecDeque<[f32; EMBEDDING]>,
    input: Vec<f32>,
}

impl Detector {
    /// `gate_db`: the margin of the gate on quiet, 0 — no gate, every frame is scored.
    pub fn new(features: Features, model: Mlp, threshold: f32, patience: usize, gate_db: f64) -> Result<Self, String> {
        if model.inputs() == 0 || model.inputs() % EMBEDDING != 0 {
            return Err(format!("the model {} takes {} numbers, not whole embeddings of {EMBEDDING}", model.name, model.inputs()));
        }
        Ok(Self {
            gate: (gate_db > 0.0).then(|| Gate::new(gate_db)),
            features,
            trigger: Trigger::new(threshold, patience),
            window: VecDeque::with_capacity(model.inputs() / EMBEDDING),
            input: Vec::with_capacity(model.inputs()),
            model,
        })
    }

    pub fn frame(&mut self, frame: &[i16]) -> TractResult<Heard> {
        let fed = match &mut self.gate {
            Some(gate) => gate.feed(frame),
            None => vec![frame.to_vec()],
        };
        for frame in &fed {
            if let Some(embedding) = self.features.push(frame)? {
                if self.window.len() == self.window.capacity() {
                    self.window.pop_front();
                }
                self.window.push_back(embedding);
            }
        }
        // like the Python loop: one score per frame that came in, of the window after everything the gate released
        let score = (!fed.is_empty() && self.window.len() == self.window.capacity()).then(|| {
            self.input.clear();
            self.input.extend(self.window.iter().flatten());
            self.model.score(&self.input)
        });
        let fired = self.trigger.step(score);
        Ok(Heard { score, fired })
    }

    /// Since the last call: the share of frames that reached the models and the noise floor in dBFS.
    /// None without a gate or without frames.
    pub fn gate_stats(&mut self) -> Option<(f64, f64)> {
        let gate = self.gate.as_mut()?;
        let stats = (gate.seen > 0).then(|| (gate.fed as f64 / gate.seen as f64, gate.floor_dbfs()));
        (gate.seen, gate.fed) = (0, 0);
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_after_enough_frames_in_a_row() {
        let mut trigger = Trigger::new(0.5, 2);
        assert!(!trigger.step(Some(0.9)));
        assert!(!trigger.step(Some(0.2)), "the streak broke");
        assert!(!trigger.step(Some(0.5)));
        assert!(!trigger.step(None), "quiet breaks it too");
        assert!(!trigger.step(Some(0.7)));
        assert!(trigger.step(Some(0.6)), "two in a row, the threshold itself counts");
    }

    #[test]
    fn rests_after_firing() {
        let mut trigger = Trigger::new(0.5, 2);
        assert_eq!((0..4).filter(|_| trigger.step(Some(0.9))).count(), 1);
        assert_eq!((0..COOLDOWN - 2).filter(|_| trigger.step(Some(0.9))).count(), 0, "the same phrase, still sounding");
        assert!(!trigger.step(Some(0.9)));
        assert!(trigger.step(Some(0.9)), "two seconds later it may fire again");
    }

    #[test]
    fn a_patience_of_one_fires_at_once() {
        let mut trigger = Trigger::new(0.5, 1);
        assert!(trigger.step(Some(0.5)));
        assert!(!Trigger::new(0.5, 0).step(Some(0.4)), "zero is taken as one");
    }
}
