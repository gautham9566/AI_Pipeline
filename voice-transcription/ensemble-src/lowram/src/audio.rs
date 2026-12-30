//! Decode once per input. Neither the recognizers nor TinyLID reopen the file.
use crate::engine::RATE;
use std::{fs::File, path::Path, sync::OnceLock};
use symphonia::core::{
    codecs::{audio::AudioDecoderOptions, registry::CodecRegistry},
    formats::{FormatOptions, TrackType, probe::Hint},
    io::MediaSourceStream,
};

fn codecs() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder::<symphonia_opus::OpusDecoder>();
        registry
    })
}

const BLOCK: usize = RATE / 5;
const EMPTY: &str = "Empty audio or missing sampling rate";
const UNSUPPORTED: &str = "Empty audio or unsupported sampling rate";

/// The stock resampler works in rational phases, with a finite window on
/// either side of each output. Begin every slice on the exact global phase
/// grid and discard the margins. Only the actual file edges get renormalized.
struct Pcm {
    rate: u32,
    samples: Vec<f32>,
    step: usize,
    step_out: usize,
    history: usize,
    history_out: usize,
    lookahead: usize,
    started: bool,
}

impl Pcm {
    fn new(rate: u32) -> Result<Self, String> {
        if rate == 0 {
            return Err(EMPTY.into());
        }
        if !tinyasr::lid::RATES.contains(&rate) {
            return Err(UNSUPPORTED.into());
        }
        let from = rate as usize;
        let (mut a, mut b) = (from, RATE);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (down, up) = (from / a, RATE / a);
        // A fifth of a second is exact for common rates. For other rates
        // one second always starts at phase zero and contains five blocks.
        let divisor = if from % 5 == 0 { 5 } else { 1 };
        let step = from / divisor;
        let step_out = RATE / divisor;
        // Same half-width as tinyasr::lid::resample. Round the left margin
        // up to an integral phase period to keep all dot products identical.
        let cutoff = (RATE as f64 / from as f64).min(1.);
        let lookahead = if from == RATE {
            0
        } else {
            (16. / cutoff).ceil() as usize
        };
        let periods = lookahead.div_ceil(down);
        let history = periods * down;
        debug_assert!(history <= step);
        Ok(Self {
            rate,
            samples: Vec::with_capacity(history + step + lookahead),
            step,
            step_out,
            history,
            history_out: periods * up,
            lookahead,
            started: false,
        })
    }

    fn push(
        &mut self,
        mut input: &[f32],
        emit: &mut impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        while !input.is_empty() {
            let left = if self.started { self.history } else { 0 };
            let target = left + self.step + self.lookahead;
            let n = input.len().min(target - self.samples.len());
            self.samples.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.samples.len() == target {
                self.output(false, emit)?;
                // Retain the preceding filter support and all unconsumed samples.
                self.samples.drain(..left + self.step - self.history);
                self.started = true;
            }
        }
        Ok(())
    }

    fn finish(mut self, emit: &mut impl FnMut(&[f32]) -> Result<(), String>) -> Result<(), String> {
        if self.samples.is_empty() {
            return if self.started {
                Ok(())
            } else {
                Err(EMPTY.into())
            };
        }
        self.output(true, emit)
    }

    fn output(
        &mut self,
        eof: bool,
        emit: &mut impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut converted;
        let values = if self.rate == RATE as u32 {
            &mut self.samples[..]
        } else {
            converted = tinyasr::lid::resample(&self.samples, self.rate, RATE as u32);
            let first = if self.started { self.history_out } else { 0 };
            let end = if eof {
                converted.len()
            } else {
                first + self.step_out
            };
            &mut converted[first..end]
        };
        if values.is_empty() && !self.started {
            return Err(UNSUPPORTED.into());
        }
        for block in values.chunks_mut(BLOCK) {
            for v in block.iter_mut() {
                if !v.is_finite() {
                    return Err("Non-finite input sample".into());
                }
                *v = v.clamp(-1., 1.);
            }
            emit(block)?;
        }
        Ok(())
    }
}

/// Downmix the packet in place. Each destination precedes the next source.
fn mono(packet: &mut [f32], channels: usize) -> &[f32] {
    if channels == 1 {
        return packet;
    }
    let frames = packet.len() / channels;
    for i in 0..frames {
        let begin = i * channels;
        packet[i] = packet[begin..begin + channels].iter().sum::<f32>() / channels as f32;
    }
    &packet[..frames]
}

/// Decode a single local file, retaining one decoder packet and a bounded
/// rolling resampler window. A callback failure immediately stops decoding.
pub fn decode(
    path: &Path,
    mut emit: impl FnMut(&[f32]) -> Result<(), String>,
) -> Result<(), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("Expected a local audio file".into());
    }
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let input = MediaSourceStream::new(Box::new(file), Default::default());
    let opts = FormatOptions::default();
    let mut reader = symphonia::default::get_probe()
        .probe(&hint, input, opts, Default::default())
        .map_err(|e| format!("Cannot read container: {e}"))?;
    let track = reader
        .default_track(TrackType::Audio)
        .ok_or("No audio track")?;
    let id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or("No audio parameters")?;
    let mut decoder = codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| format!("Unsupported codec: {e}"))?;
    let mut pcm: Option<Pcm> = None;
    let mut buffer = Vec::<f32>::new();
    while let Some(packet) = reader.next_packet().map_err(|e| e.to_string())? {
        if packet.track_id != id {
            continue;
        }
        let audio = decoder
            .decode(&packet)
            .map_err(|e| format!("Audio decode error: {e}"))?;
        let channels = audio.spec().channels().count();
        let rate = audio.spec().rate();
        if channels == 0 || pcm.as_ref().is_some_and(|p| p.rate != rate) {
            return Err("Empty or changing channel/sample rate layout".into());
        }
        let stream = match &mut pcm {
            Some(s) => s,
            None => pcm.insert(Pcm::new(rate)?),
        };
        buffer.resize(audio.samples_interleaved(), 0.);
        audio.copy_to_slice_interleaved(&mut buffer);
        stream.push(mono(&mut buffer, channels), &mut emit)?;
    }
    pcm.ok_or(EMPTY)?.finish(&mut emit)
}

#[cfg(windows)]
pub fn choose() -> Result<Vec<std::path::PathBuf>, String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};
    use windows_sys::Win32::UI::Controls::Dialogs::*;
    let filter:Vec<_>="Audio\0*.wav;*.flac;*.mp3;*.m4a;*.aac;*.opus;*.ogg;*.webm;*.mp4;*.mkv;*.aiff\0All files\0*.*\0\0"
        .encode_utf16().collect();
    let title: Vec<_> = "TinyASR V3  |  Select recordings for offline transcription\0"
        .encode_utf16()
        .collect();
    let mut paths = vec![0u16; 65536];
    // Zeroes are the documented null/disabled values for unused fields. The UTF-16
    // buffers remain alive through this synchronous call, which gets their capacity.
    let mut dialog: OPENFILENAMEW = unsafe { std::mem::zeroed() };
    dialog.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
    dialog.lpstrTitle = title.as_ptr();
    dialog.lpstrFilter = filter.as_ptr();
    dialog.lpstrFile = paths.as_mut_ptr();
    dialog.nMaxFile = paths.len() as u32;
    dialog.Flags = OFN_EXPLORER
        | OFN_FILEMUSTEXIST
        | OFN_PATHMUSTEXIST
        | OFN_NOCHANGEDIR
        | OFN_ALLOWMULTISELECT;
    if unsafe { GetOpenFileNameW(&mut dialog) } == 0 {
        let err = unsafe { CommDlgExtendedError() };
        return if err == 0 {
            Ok(vec![])
        } else {
            Err(format!("File picker error {err}"))
        };
    }
    let mut items = paths
        .split(|&v| v == 0)
        .take_while(|s| !s.is_empty())
        .map(|s| PathBuf::from(OsString::from_wide(s)));
    let first = items.next().ok_or("No file selected")?;
    let files: Vec<_> = items.map(|p| first.join(p)).collect();
    Ok(if files.is_empty() { vec![first] } else { files })
}

#[cfg(not(windows))]
pub fn choose() -> Result<Vec<std::path::PathBuf>, String> {
    Err("Supply a path to a local file".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(rate: u32, count: usize) {
        let input: Vec<_> = (0..count)
            .map(|i| {
                let code = (i as u32).wrapping_mul(2_654_435_761);
                (code >> 8) as f32 / 6_500_000. - 1.2
            })
            .collect();
        let expected = tinyasr::lid::resample(&input, rate, RATE as u32);
        let mut output = Vec::new();
        let mut sizes = Vec::new();
        let mut collect = |part: &[f32]| {
            sizes.push(part.len());
            output.extend_from_slice(part);
            Ok(())
        };
        let mut state = Pcm::new(rate).unwrap();
        let bound = state.history + state.step + state.lookahead;
        let mut at = 0;
        for take in [1, 13, 1117, 16_384, 5, 257].into_iter().cycle() {
            let end = (at + take).min(count);
            state.push(&input[at..end], &mut collect).unwrap();
            assert!(state.samples.len() <= bound);
            at = end;
            if at == count {
                break;
            }
        }
        state.finish(&mut collect).unwrap();
        assert_eq!(output.len(), expected.len(), "rate {rate}, input {count}");
        assert!(sizes.iter().all(|&n| (1..=BLOCK).contains(&n)));
        assert!(sizes[..sizes.len() - 1].iter().all(|&n| n == BLOCK));
        for (i, (&got, want)) in output.iter().zip(expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.clamp(-1., 1.).to_bits(),
                "rate {rate}, input {count}, index {i}"
            );
        }
    }

    #[test]
    fn incremental_matches_full_resampling_at_arbitrary_packet_cuts() {
        for rate in [
            1000, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000, 192000, 768000, 44117,
        ] {
            let n = Pcm::new(rate).unwrap().step;
            compare(rate, 3 * n + 37);
        }
    }

    #[test]
    fn last_block_handles_exact_cuts_and_partial_filter_support() {
        for rate in [8000, 16000, 44100, 48000] {
            let state = Pcm::new(rate).unwrap();
            let cut = state.step + state.lookahead;
            for n in [
                5,
                cut - 1,
                cut,
                cut + 1,
                cut + state.step,
                cut + state.step + 1,
            ] {
                compare(rate, n);
            }
        }
    }

    #[test]
    fn packet_downmix_preserves_channel_average() {
        let mut stereo = [1., -1., 0.5, 1., -1., 0.];
        assert_eq!(mono(&mut stereo, 2), &[0., 0.75, -0.5]);
        let mut multi = [0.25, 0.5, 0., 1., -1., 0.];
        assert_eq!(mono(&mut multi, 3), &[0.25, 0.]);
    }

    #[test]
    fn failures_stop_without_emitting_an_invalid_block() {
        assert!(Pcm::new(0).is_err());
        assert!(Pcm::new(999).is_err());
        assert!(Pcm::new(768_001).is_err());
        let mut invalid = Pcm::new(RATE as u32).unwrap();
        let mut reject = |_: &[f32]| -> Result<(), String> { panic!("unexpected output") };
        invalid.push(&[f32::NAN], &mut reject).unwrap();
        assert!(invalid.finish(&mut reject).is_err());
        assert!(Pcm::new(44100).unwrap().finish(&mut reject).is_err());
        let mut s = Pcm::new(48000).unwrap();
        let mut calls = 0;
        let rc = s.push(&vec![0.; 48_000], &mut |_| {
            calls += 1;
            Err("stop".into())
        });
        assert_eq!(rc, Err("stop".into()));
        assert_eq!(calls, 1);
    }
}
