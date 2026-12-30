//! Direct Rust bindings to the stock and adapted recognition libraries.
//! One immutable set of weights can serve multiple independent decode sessions.

use crate::merge::Word;
use std::{fs, path::Path};
use tinyasr::lid;

const RATE: usize = 16_000;

pub struct Detector(lid::Model);

impl Detector {
    pub fn load(assets: &Path) -> Result<Self, String> {
        let mut model = lid::Model::from_file(assets.join("tinylid.bin"))
            .map_err(|e| format!("TinyLID load failed: {e}"))?;
        let vad = fs::read(assets.join("silero_vad.onnx"))
            .map_err(|e| format!("Silero VAD read failed: {e}"))?;
        model
            .set_vad(&vad)
            .map_err(|e| format!("Silero VAD load failed: {e}"))?;
        Ok(Self(model))
    }

    pub fn languages(&self) -> Vec<String> {
        self.0.languages().to_vec()
    }

    pub fn speech(&self, x: &[f32]) -> Vec<f32> {
        self.0.speech(x).expect("Detector::load installed the VAD")
    }

    pub fn identify(&self, x: &[f32]) -> Vec<f64> {
        if x.is_empty() {
            return vec![0.0; self.0.languages().len()];
        }
        self.0
            .predict(x, lid::Mode::Fast)
            .into_iter()
            .map(f64::from)
            .collect()
    }
}

pub enum Recognizer {
    Stock(Box<tinyasr::Models>),
    Adapted(Box<tinyasr_adapt::Models>),
}

impl Recognizer {
    pub fn load(assets: &Path, pack: &str, adapted: bool, threads: usize) -> Result<Self, String> {
        let vad = assets.join("silero_vad.onnx");
        // load_file reads the network one tensor at a time, avoiding an extra
        // full model allocation for each simultaneous cold load.
        if adapted {
            let dir = assets.join("m4a");
            let mut m = tinyasr_adapt::Models::load_file(dir.join("model.tzf"), vad)
                .map_err(|e| format!("M4A-2 load failed: {e}"))?;
            let sidecar = fs::read(dir.join("dynamic.mdyn"))
                .map_err(|e| format!("M4A-2 sidecar read failed: {e}"))?;
            m.attach_m4a(&sidecar)
                .map_err(|e| format!("M4A-2 sidecar invalid: {e}"))?;
            m.set_threads(threads);
            Ok(Self::Adapted(Box::new(m)))
        } else {
            if pack.is_empty() || !pack.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
                return Err(format!("Invalid language pack {pack}"));
            }
            let mut m = tinyasr::Models::load_file(assets.join(format!("{pack}.tzf")), vad)
                .map_err(|e| format!("Cannot load {pack}: {e}"))?;
            m.set_threads(threads);
            Ok(Self::Stock(Box::new(m)))
        }
    }

    pub fn decode(&self, x: &[f32], profile: &str, live: bool) -> Result<Vec<Word>, String> {
        match self {
            Self::Stock(model) => decode_stock(model, x, profile, live),
            Self::Adapted(model) if profile == "hi" => decode_adapted(model, x, profile, live),
            Self::Adapted(_) => Err("M4A-2 requires the hi profile".into()),
        }
    }
}

// Keep the centisecond rounding of V1's native JSON boundary, without creating
// or parsing any intermediate JSON. This affects word choices at time seams.
fn centis(t: f32) -> f64 {
    if t.is_finite() {
        (f64::from(t) * 100.0).round() / 100.0
    } else {
        0.0
    }
}

// These two statically linked backends have the same public API, but separate
// Word and Event types and different TDT search implementations.
macro_rules! decoder {
    ($name:ident, $api:ident, $adapted:expr) => {
        fn $name(
            m: &$api::Models,
            x: &[f32],
            profile: &str,
            live: bool,
        ) -> Result<Vec<Word>, String> {
            if !m.langs().contains(&profile) {
                return Err(format!("Model does not support {profile}"));
            }
            let mut raw = Vec::new();
            if live {
                let mut session = $api::Session::new(m, profile, $api::Options::default())?;
                let chunk = if $adapted {
                    // The selected package commits the 20 ms push size.
                    320
                } else {
                    16 * m.chunk_ms().max(1) as usize
                };
                let mut collect = |events: Vec<$api::Event>| {
                    for e in events {
                        match e {
                            $api::Event::Commit(words) => raw.extend(words),
                            $api::Event::Replace(words) => raw = words,
                            _ => {}
                        }
                    }
                };
                for part in x.chunks(chunk) {
                    collect(session.push(part));
                }
                collect(session.finish());
            } else {
                let mut file = $api::Transcription::new(m, profile, $api::DEFAULT_BEAM)?;
                if $adapted {
                    file.push(x);
                } else {
                    for part in x.chunks(RATE) {
                        file.push(part);
                        raw.extend(file.by_ref().flatten());
                    }
                }
                file.finish();
                raw.extend(file.flatten());
            }
            let duration = x.len() as f64 / RATE as f64;
            let mut words = Vec::with_capacity(raw.len());
            for w in raw {
                let start = centis(w.start);
                let end = centis(w.end);
                if !w.text.trim().is_empty() && start >= 0.0 && start <= end && start < duration {
                    // Scores come from the selected path, before duration or contextual bonuses.
                    // They are model-specific log probabilities, not calibrated word posteriors.
                    let (sum, count) = w.lexical;
                    let token_count = (count > 0 && sum.is_finite()).then_some(count);
                    words.push(Word {
                        text: w.text,
                        start,
                        end: end.min(duration),
                        join: w.join,
                        token_logp: token_count.map(|n| sum / n as f64),
                        token_count,
                        ..Word::default()
                    });
                }
            }
            Ok(words)
        }
    };
}

decoder!(decode_stock, tinyasr, false);
decoder!(decode_adapted, tinyasr_adapt, true);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_handles_are_shareable() {
        fn can_share<T: Send + Sync>() {}
        can_share::<Detector>();
        can_share::<Recognizer>();
        assert_eq!(centis(0.125), 0.13);
        assert_eq!(centis(2.23999), 2.24);
    }

    #[test]
    fn detector_respects_silence() {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets");
        let detector = Detector::load(&assets).unwrap();
        let silence = vec![0.0; RATE];
        assert!(detector.speech(&silence).is_empty());
        let probs = detector.identify(&silence);
        assert_eq!(probs.len(), detector.languages().len());
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-4);
    }
}
