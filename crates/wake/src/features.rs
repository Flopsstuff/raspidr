//! openWakeWord's features: sound → melspectrogram → embeddings, one embedding of 96 numbers per 80 ms frame.
//!
//! The two models are openWakeWord's own ONNX files, run by tract.  The Python detector calls the embedding model
//! on the last 76 mel frames after every frame of sound, though only 8 of them are new.  That model is convolutional
//! along time with no padding there and a total stride of 8, so running it over a long sequence gives exactly the
//! embeddings of the separate windows — only the Reshape at each end of the graph pins it to one window.  Here the
//! two Reshapes are taken out and tract-pulse turns the rest into a stream: it is fed 8 new mel frames at a time and
//! keeps the earlier activations.  On the Pi that is 6 ms a frame instead of 20 (TFLite) or 47 (tract, whole window).
//!
//! The price is a fixed placement of the windows: each ends 4 mel frames (40 ms) before the newest one.  With the
//! sound fed 40 ms later the Python detector computes the very same numbers (tests/golden/gen.py checks it).

use std::path::Path;

use tract_onnx::pb;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::{bail, ensure, TractErrorContext};
use tract_pulse::internal::{PulsedModel, PulsedModelExt};

use crate::FRAME;

/// Numbers in one embedding.
pub const EMBEDDING: usize = 96;
pub const MELSPECTROGRAM: &str = "melspectrogram.onnx";
pub const EMBEDDING_MODEL: &str = "embedding_model.onnx";

const MEL_BINS: usize = 32;
/// Mel frames a frame of sound adds: a hop of 10 ms.
const MEL_FRAMES: usize = 8;
/// Samples before a frame of sound that its mel frames reach back to (the transform's window is 32 ms).
const CONTEXT: usize = 480;

pub struct Features {
    melspectrogram: Arc<TypedRunnableModel>,
    stream: TypedSimpleState,
    /// Embeddings the stream still gives before its first whole window: they are dropped.
    warming: usize,
    tail: Vec<f32>,
}

impl Features {
    /// From the folder with openWakeWord's `melspectrogram.onnx` and `embedding_model.onnx`.
    pub fn load(folder: &Path) -> TractResult<Self> {
        let melspectrogram = tract_onnx::onnx()
            .model_for_path(folder.join(MELSPECTROGRAM))?
            .with_input_fact(0, f32::fact([1, CONTEXT + FRAME]).into())?
            .into_optimized()?
            .into_runnable()?;

        let mut proto = tract_onnx::onnx().proto_model_for_path(folder.join(EMBEDDING_MODEL))?;
        unpin(&mut proto)?;
        // the shapes the file declares are those of one window
        let model = tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true).model_for_proto_model(&proto)?;
        let frames = model.symbols.sym("S");
        let model = model
            .with_input_fact(0, f32::fact([1.to_dim(), 1.to_dim(), frames.to_dim(), MEL_BINS.to_dim()]).into())?
            .into_typed()?
            .into_decluttered()?;
        let pulsed = PulsedModel::new(&model, frames, &MEL_FRAMES.to_dim())?;
        let delay = pulsed.output_fact(0)?.stream.as_ref().map_or(0, |stream| stream.delay);
        let stream = pulsed.into_typed()?.into_optimized()?.into_runnable()?.spawn()?;
        Ok(Self { melspectrogram, stream, warming: delay, tail: vec![0.0; CONTEXT] })
    }

    /// Takes a frame of sound; gives the embedding of the newest whole window, None while the stream is still
    /// filling up (the first 0.72 s).
    pub fn push(&mut self, frame: &[i16]) -> TractResult<Option<[f32; EMBEDDING]>> {
        ensure!(frame.len() == FRAME, "a frame is {FRAME} samples, not {}", frame.len());
        let mut sound = std::mem::take(&mut self.tail);
        sound.extend(frame.iter().map(|sample| *sample as f32)); // the models were trained on the int16 scale
        self.tail = sound[FRAME..].to_vec();
        let mel = self.melspectrogram.run(tvec!(Tensor::from_shape(&[1, CONTEXT + FRAME], &sound)?.into()))?;
        // openWakeWord's own scaling of the melspectrogram
        let mel: Vec<f32> = mel[0].to_plain_array_view::<f32>()?.iter().map(|v| v / 10.0 + 2.0).collect();
        ensure!(mel.len() == MEL_FRAMES * MEL_BINS, "the melspectrogram gave {} numbers", mel.len());
        let out = self.stream.run(tvec!(Tensor::from_shape(&[1, 1, MEL_FRAMES, MEL_BINS], &mel)?.into()))?;
        if self.warming > 0 {
            self.warming -= 1;
            return Ok(None);
        }
        let out = out[0].to_plain_array_view::<f32>()?;
        ensure!(out.len() == EMBEDDING, "the embedding model gave {} numbers", out.len());
        let mut embedding = [0.0; EMBEDDING];
        for (slot, value) in embedding.iter_mut().zip(out.iter()) {
            *slot = *value;
        }
        Ok(Some(embedding))
    }

}

/// Takes the Reshape at each end out of openWakeWord's embedding graph: [N, 76, 32, 1] → [N, 1, 76, 32] on the way
/// in and [N, 96, 1, 1] → [N, 1, 1, 96] on the way out.  What is left takes [1, 1, frames, 32] and gives
/// [1, 96, embeddings, 1].  Anything that does not look like that graph is refused.
fn unpin(model: &mut pb::ModelProto) -> TractResult<()> {
    let graph = model.graph.as_mut().context("no graph")?;
    let reshapes: Vec<usize> = graph.node.iter().enumerate().filter(|(_, node)| node.op_type == "Reshape").map(|(i, _)| i).collect();
    let [first, last] = reshapes[..] else { bail!("expected a Reshape at each end, found {}", reshapes.len()) };
    let constants: Vec<&str> = graph.initializer.iter().map(|tensor| tensor.name.as_str()).collect();
    let inputs: Vec<&str> = graph.input.iter().map(|input| input.name.as_str()).filter(|name| !constants.contains(name)).collect();
    let (sound, inside) = (graph.node[first].input[0].clone(), graph.node[first].output[0].clone());
    let (embeddings, out) = (graph.node[last].input[0].clone(), graph.node[last].output[0].clone());
    ensure!(inputs == [sound.as_str()], "the first Reshape does not take the graph's input");
    ensure!(graph.output.len() == 1 && graph.output[0].name == out, "the last Reshape does not give the graph's output");
    graph.node.remove(last);
    graph.node.remove(first);
    for node in &mut graph.node {
        for name in &mut node.input {
            if *name == inside {
                name.clone_from(&sound);
            }
        }
        for name in &mut node.output {
            if *name == embeddings {
                name.clone_from(&out);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config, golden};

    /// Needs openWakeWord's models, which are not in the repository: they are looked for where the assistant has
    /// them (the `.venv` of the project, also from a worktree under it) or in RASPIDR_WAKE_FEATURES.
    fn load() -> Option<Features> {
        let setting = std::env::var("RASPIDR_WAKE_FEATURES").ok();
        let Some(folder) = config::features_folder(&golden::root(), setting.as_deref()) else {
            eprintln!("SKIPPED: openWakeWord's models not found (set RASPIDR_WAKE_FEATURES to their folder)");
            return None;
        };
        Some(Features::load(&folder).unwrap())
    }

    /// The numbers of tests/golden/gen.py: onnxruntime over openWakeWord's own files, window by window.
    #[test]
    fn gives_the_embeddings_of_openwakeword() {
        let Some(mut features) = load() else { return };
        let golden = golden::section("features");
        let (frames, seed) = (golden::numbers::<usize>(&golden["frames"])[0], golden::numbers::<u32>(&golden["seed"])[0]);
        let sound = golden::speechlike(frames, seed);
        let got: Vec<_> = sound.chunks_exact(FRAME).map(|frame| features.push(frame).unwrap()).collect();
        assert!(got[..9].iter().all(Option::is_none), "nothing before the first whole window");
        for pulse in golden::numbers::<usize>(&golden["pulses"]) {
            let want = golden::numbers::<f32>(&golden[&format!("pulse {pulse}")]);
            let got = got[pulse].expect("an embedding");
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(want.len() == EMBEDDING && worst < 2e-3, "pulse {pulse}: off by {worst}");
        }
    }
}
