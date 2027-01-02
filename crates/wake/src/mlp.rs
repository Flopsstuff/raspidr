//! Our classifier (training/train.py), the same arithmetic as `NpzModel` in src/wakeword.py: two layers of
//! Linear → LayerNorm → ReLU and a Linear with a sigmoid, over the last 16 embeddings (16 × 96 numbers).

use std::path::Path;

use crate::npz::{self, Array};

struct Layer {
    weight: Vec<f32>, // [outputs, inputs], row by row
    bias: Vec<f32>,
    gain: Vec<f32>,
    shift: Vec<f32>,
    inputs: usize,
}

/// The sum of the products, in eight running sums: a plain `.sum()` must add in order, which keeps the compiler
/// from using the CPU's vector instructions (0.6 ms a frame on the Pi for the first layer instead of 0.1).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a8.remainder().iter().zip(b8.remainder()).map(|(a, b)| a * b).sum();
    let mut sums = [0f32; 8];
    for (a, b) in a8.zip(b8) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>() + tail
}

impl Layer {
    fn run(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        for (row, bias) in self.weight.chunks_exact(self.inputs).zip(&self.bias) {
            out.push(dot(row, x) + bias);
        }
        let n = out.len() as f32;
        let mean = out.iter().sum::<f32>() / n;
        let var = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let scale = 1.0 / (var + 1e-5).sqrt();
        for ((v, gain), shift) in out.iter_mut().zip(&self.gain).zip(&self.shift) {
            *v = ((*v - mean) * scale * gain + shift).max(0.0);
        }
    }
}

pub struct Mlp {
    pub name: String,
    layers: [Layer; 2],
    last: Vec<f32>,
    last_bias: f32,
}

impl Mlp {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        if bytes.starts_with(b"version https://git-lfs") {
            return Err(format!("{} is a Git LFS pointer, not the model: run `git lfs pull`", path.display()));
        }
        Self::from_npz(&bytes, name).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_npz(bytes: &[u8], name: String) -> Result<Self, String> {
        let mut arrays = npz::read(bytes)?;
        let mut take = |key: &str, rank: usize| -> Result<Array, String> {
            let array = arrays.remove(key).ok_or_else(|| format!("no array {key}"))?;
            if array.shape.len() != rank {
                return Err(format!("{key} has the shape {:?}", array.shape));
            }
            Ok(array)
        };
        let mut layer = |n: usize| -> Result<Layer, String> {
            let weight = take(&format!("w{n}"), 2)?;
            let (outputs, inputs) = (weight.shape[0], weight.shape[1]);
            let mut side = |key: String| -> Result<Vec<f32>, String> {
                let array = take(&key, 1)?;
                if array.shape[0] != outputs {
                    return Err(format!("{key} has {} values for {outputs} outputs", array.shape[0]));
                }
                Ok(array.data)
            };
            Ok(Layer { bias: side(format!("b{n}"))?, gain: side(format!("g{n}"))?, shift: side(format!("be{n}"))?, weight: weight.data, inputs })
        };
        let layers = [layer(1)?, layer(2)?];
        let (last, last_bias) = (take("w3", 2)?, take("b3", 1)?);
        if layers[1].inputs != layers[0].bias.len() || last.shape != [1, layers[1].bias.len()] || last_bias.data.len() != 1 {
            return Err("the layers do not fit each other".into());
        }
        Ok(Self { name, layers, last: last.data, last_bias: last_bias.data[0] })
    }

    /// How many numbers `score` takes.
    pub fn inputs(&self) -> usize {
        self.layers[0].inputs
    }

    /// 0..1: how much the window sounds like the wake phrase.
    pub fn score(&self, x: &[f32]) -> f32 {
        1.0 / (1.0 + (-self.logit(x)).exp())
    }

    /// The value before the sigmoid.
    pub fn logit(&self, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.inputs());
        let (mut a, mut b) = (Vec::new(), Vec::new());
        self.layers[0].run(x, &mut a);
        self.layers[1].run(&a, &mut b);
        dot(&self.last, &b) + self.last_bias
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::npz::tests::{floats, zip};

    /// A 4 → 2 → 2 → 1 model with round numbers.
    pub(crate) fn tiny() -> Vec<u8> {
        zip(&[
            ("w1.npy", floats("2, 4", &[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0])),
            ("b1.npy", floats("2,", &[0.0, 0.0])),
            ("g1.npy", floats("2,", &[1.0, 1.0])),
            ("be1.npy", floats("2,", &[0.5, 0.5])),
            ("w2.npy", floats("2, 2", &[1.0, 0.0, 0.0, 1.0])),
            ("b2.npy", floats("2,", &[0.0, 0.0])),
            ("g2.npy", floats("2,", &[2.0, 2.0])),
            ("be2.npy", floats("2,", &[0.0, 0.0])),
            ("w3.npy", floats("1, 2", &[1.0, -1.0])),
            ("b3.npy", floats("1,", &[0.0])),
        ])
    }

    #[test]
    fn computes_what_numpy_does() {
        let model = Mlp::from_npz(&tiny(), "tiny".into()).unwrap();
        assert_eq!(model.inputs(), 4);
        // layer 1: [3, -1] → normalised [1, -1] → + 0.5, ReLU → [1.5, 0]; layer 2: [1.5, 0] → [1, -1] × 2 → ReLU
        // → [2, 0]; the last one: 2 → sigmoid 0.8808
        let score = model.score(&[4.0, 1.0, 1.0, 2.0]);
        assert!((score - 0.880797).abs() < 1e-4, "{score}");
        // the mirror input gives the mirror score
        let score = model.score(&[1.0, 4.0, 2.0, 1.0]);
        assert!((score - 0.119203).abs() < 1e-4, "{score}");
    }

    /// The models of the repository against `NpzModel` of src/wakeword.py (tests/golden/gen.py).
    #[test]
    fn scores_the_real_models_as_python_does() {
        use crate::golden::{self, Noise};
        let mut checked = 0;
        for name in ["alo_iris", "hey_peedor"] {
            let model = match Mlp::load(&golden::root().join("models").join(format!("{name}.npz"))) {
                Ok(model) => model,
                Err(why) => {
                    eprintln!("SKIPPED: {why}");
                    continue;
                }
            };
            let golden = golden::section(&format!("mlp {name}"));
            let (seeds, scales) = (golden::numbers::<u32>(&golden["seeds"]), golden::numbers::<f32>(&golden["scales"]));
            for ((seed, scale), want) in seeds.iter().zip(scales).zip(golden::numbers::<f32>(&golden["logits"])) {
                let mut noise = Noise::new(*seed);
                let x: Vec<f32> = (0..model.inputs()).map(|_| (noise.next() - 32768) as f32 / scale).collect();
                let got = model.logit(&x);
                assert!((got - want).abs() < 2e-3, "{name}, seed {seed}: {got} against {want}");
                checked += 1;
            }
        }
        eprintln!("{checked} inputs compared");
    }

    #[test]
    fn refuses_a_model_that_does_not_fit() {
        let mut files = vec![("w1.npy", floats("2, 4", &[0.0; 8]))];
        assert!(Mlp::from_npz(&zip(&files), "x".into()).err().unwrap().contains("no array b1"));
        files.push(("b1.npy", floats("3,", &[0.0; 3])));
        assert!(Mlp::from_npz(&zip(&files), "x".into()).err().unwrap().contains("b1 has 3 values"));
    }
}
