//! One worker pool per transcriber. Every candidate sees the same immutable
//! samples. Cold packs are evicted between groups. Sessions are per request.
use crate::cache::{PackCache, Stats};
use crate::merge::{self, Span, Window, Word};
use crate::native::{Detector, Recognizer};
use crate::router::{self, History};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub const RATE: usize = 16000;
const FILE_STEP: usize = 12 * RATE;
const FILE_PAD: usize = 3 * RATE / 2;
const LIVE_STEP: usize = 4 * RATE;
const LIVE_PAD: usize = RATE;
const WINDOW: usize = 25600;
const HOP: usize = 8800;
const EXTRA: &str = "en@en-fa";
type Probabilities = BTreeMap<String, f64>;
type Tracks = BTreeMap<String, Vec<Word>>;

#[derive(Clone, Deserialize)]
pub struct Language {
    pub name: String,
    pub pack: String,
    pub profile: String,
}

#[derive(Deserialize)]
struct Catalog {
    languages: BTreeMap<String, Language>,
}

pub fn catalog() -> BTreeMap<String, Language> {
    serde_json::from_str::<Catalog>(include_str!("../../catalog.json"))
        .expect("validated embedded catalog")
        .languages
}

#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub languages: Option<Vec<String>>,
    pub workers: usize,
    pub cache_packs: usize,
    pub top_k: usize,
    pub use_m4a: bool,
    pub native_live: bool,
    pub exhaustive: bool,
    pub v2: bool,
    pub full: bool,
    pub prefer: Vec<String>,
}

struct Track {
    code: String,
    profile: String,
    lid: usize,
    model: usize,
}

struct Pack {
    name: String,
    adapted: bool,
}

#[derive(Serialize)]
pub struct Scores {
    start: f64,
    end: f64,
    scores: Probabilities,
}

#[derive(Serialize, Default)]
pub struct Trace {
    pub selected: Vec<String>,
    pub route: &'static str,
    pub policy: &'static str,
    pub uncertain: bool,
    suppressed: bool,
    shortlist: Vec<String>,
    evidence: BTreeMap<String, router::Signal>,
    speech_s: f64,
    spans: Vec<Span>,
    prior: Probabilities,
    windows: Vec<Scores>,
    detect_s: f64,
    decode_s: f64,
    pub offset_s: f64,
    pub keep_start_s: f64,
    pub keep_end_s: f64,
}

pub struct Block {
    pub words: Vec<Word>,
    candidates: Tracks,
    pub trace: Trace,
}

#[derive(Serialize)]
pub struct Timing {
    pub seconds: f64,
    pub audio_seconds: f64,
    pub rtf: f64,
}

#[derive(Serialize)]
pub struct Transcript {
    pub input: String,
    pub text: String,
    pub words: Vec<Word>,
    pub candidates: Tracks,
    pub blocks: Vec<Trace>,
    pub mode: &'static str,
    pub decoder: &'static str,
    pub timing: Timing,
    pub config: Config,
}

pub struct Engine {
    root: PathBuf,
    pub config: Config,
    tracks: Vec<Track>,
    packs: Vec<Pack>,
    cache: Mutex<PackCache<Result<Recognizer, String>>>,
    detector: Detector,
    pool: ThreadPool,
}

fn sec(n: usize) -> f64 {
    n as f64 / RATE as f64
}
fn round5(x: f64) -> f64 {
    (x * 1e5).round_ties_even() / 1e5
}

fn intervals(n: usize) -> Vec<(usize, usize)> {
    let size = n.min(WINDOW);
    let mut starts: Vec<_> = (0..=n - size).step_by(HOP).collect();
    if n - size > starts[starts.len() - 1] + 2880 {
        starts.push(n - size);
    }
    starts.into_iter().map(|i| (i, i + size)).collect()
}

fn routing_score(prior: f64, windows: &[Window], i: usize) -> f64 {
    let mut values: Vec<_> = windows.iter().map(|w| w.probs[i]).collect();
    values.sort_by(|a, b| b.total_cmp(a));
    let peak = values.iter().take(2).sum::<f64>() / values.len().clamp(1, 2) as f64;
    0.45 * prior + 0.40 * peak + 0.15 * values.iter().sum::<f64>() / values.len().max(1) as f64
}

impl Engine {
    pub fn new(assets: &Path, mut cfg: Config) -> Result<Self, String> {
        if !(1..=38).contains(&cfg.workers) || !(1..=75).contains(&cfg.top_k) {
            return Err("Workers must be 1–38 and top-k must be 1–75".into());
        }
        if !(1..=39).contains(&cfg.cache_packs) {
            return Err("Pack cache size must be 1–39".into());
        }
        let all = catalog();
        if cfg.exhaustive && cfg.languages.is_some() {
            return Err("Choose a language list or exhaustive mode".into());
        }
        let mut codes: Vec<_> = cfg
            .languages
            .clone()
            .unwrap_or_else(|| all.keys().cloned().collect());
        let mut seen = std::collections::HashSet::new();
        codes.retain(|c| seen.insert(c.clone()));
        if codes.is_empty() || (cfg.use_m4a && !codes.iter().any(|c| c == "hi")) {
            return Err("Select languages, including hi if using M4A-2".into());
        }
        if cfg.exhaustive {
            codes.push(EXTRA.into());
        }
        cfg.top_k = if cfg.exhaustive {
            codes.len()
        } else {
            cfg.top_k.min(codes.len())
        };
        if let Some(code) = cfg.prefer.iter().find(|c| !codes.contains(c)) {
            return Err(format!(
                "Preferred language {code} is outside the candidate set. See --list"
            ));
        }
        let detector = Detector::load(assets)?;
        let labels = detector.languages();
        let mut map = HashMap::new();
        let mut packs = vec![];
        let mut tracks = vec![];
        for code in codes {
            if code == EXTRA && !cfg.exhaustive {
                return Err("Unknown language. See --list".into());
            }
            let key = if code == EXTRA { "en" } else { &code };
            let info = all
                .get(key)
                .ok_or_else(|| format!("Unknown language {code}. See --list"))?;
            let label = match key {
                "nb" | "nn" => "no",
                _ => key,
            };
            let lid = labels
                .iter()
                .position(|s| s == label)
                .ok_or_else(|| format!("TinyLID lacks {label}"))?;
            let adapted = code == "hi" && cfg.use_m4a;
            let name = if code == EXTRA { "en-fa" } else { &info.pack };
            let model = *map.entry((name.to_owned(), adapted)).or_insert_with(|| {
                packs.push(Pack {
                    name: name.into(),
                    adapted,
                });
                packs.len() - 1
            });
            tracks.push(Track {
                code,
                profile: info.profile.clone(),
                lid,
                model,
            });
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(cfg.workers)
            .stack_size(4 * 1024 * 1024)
            .thread_name(|i| format!("asr-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            root: assets.to_path_buf(),
            cache: Mutex::new(PackCache::new(cfg.cache_packs)),
            config: cfg,
            tracks,
            packs,
            detector,
            pool,
        })
    }

    fn identify(&self, pcm: &[f32]) -> Vec<f64> {
        let probs = self.detector.identify(pcm);
        self.tracks.iter().map(|t| probs[t.lid]).collect()
    }

    fn analyze(
        &self,
        x: &[f32],
        speech: &[f32],
        history: &History,
    ) -> (Vec<f64>, Vec<Window>, Vec<usize>) {
        let prior = self.identify(speech);
        let ranges = intervals(x.len());
        let windows: Vec<_> = ranges
            .par_iter()
            .filter_map(|&(lo, hi)| {
                let samples = &x[lo..hi];
                if !samples.iter().any(|v| f64::from(v.abs()) >= 1e-4) {
                    return None;
                }
                let probs = if samples.len() == x.len() {
                    prior.clone()
                } else {
                    self.identify(samples)
                };
                Some(Window {
                    start: sec(lo),
                    end: sec(hi),
                    probs,
                })
            })
            .collect();
        let mut order: Vec<_> = (0..self.tracks.len()).collect();
        let rank: Vec<_> = prior
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let score = routing_score(p, &windows, i);
                let code = &self.tracks[i].code;
                if self.config.v2 || score < 0.025 {
                    return score;
                }
                let boost = if self.config.prefer.contains(code) {
                    0.10
                } else {
                    0.
                };
                score + boost + 0.045 * history.support(code)
            })
            .collect();
        // Stable tie-break is the catalog or user supplied order.
        order.sort_by(|a, b| rank[*b].total_cmp(&rank[*a]));
        if self.config.top_k < order.len() && self.tracks.iter().any(|t| t.code == "nb") {
            if let Some(j) = order.iter().position(|&i| self.tracks[i].code == "nn") {
                let idx = order.remove(j);
                order.push(idx);
            }
        }
        order.truncate(self.config.top_k);
        (prior, windows, order)
    }

    pub fn cache_stats(&self) -> Stats {
        self.cache.lock().expect("pack cache").stats()
    }

    fn decode_group(
        &self,
        indices: &[usize],
        x: &[f32],
        live: bool,
    ) -> Result<Vec<Vec<Word>>, String> {
        let mut keys = Vec::with_capacity(indices.len());
        for &index in indices {
            let key = self.tracks[index].model;
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        let mut decoded = vec![Vec::new(); indices.len()];
        // One coordinator reserves a group. Rayon workers borrow the cache
        // immutably and only synchronize when profiles share the same cold pack.
        let mut cache = self.cache.lock().map_err(|_| "Pack cache unavailable")?;
        for group in keys.chunks(self.config.cache_packs) {
            cache.prepare(group);
            indices
                .par_iter()
                .zip(decoded.par_iter_mut())
                .try_for_each(|(&i, output)| {
                    let t = &self.tracks[i];
                    if !group.contains(&t.model) {
                        return Ok::<(), String>(());
                    }
                    let pack = &self.packs[t.model];
                    let model = cache
                        .get_or_init(t.model, || {
                            Recognizer::load(
                                &self.root,
                                &pack.name,
                                pack.adapted,
                                if pack.adapted { 2 } else { 1 },
                            )
                        })
                        .as_ref()
                        .map_err(Clone::clone)?;
                    *output = model.decode(x, &t.profile, live)?;
                    Ok(())
                })?;
        }
        Ok(decoded)
    }

    fn chunk(&self, x: &[f32], streaming: bool, history: &mut History) -> Result<Block, String> {
        let begin = Instant::now();
        history.tick();
        let speech = self.detector.speech(x);
        if speech.is_empty() {
            let mut candidates = Tracks::new();
            if self.config.top_k == self.tracks.len() {
                for tr in &self.tracks {
                    candidates.insert(tr.code.clone(), vec![]);
                }
            }
            return Ok(Block {
                words: vec![],
                candidates,
                trace: Trace {
                    route: "silence",
                    policy: "silence",
                    detect_s: begin.elapsed().as_secs_f64(),
                    ..Default::default()
                },
            });
        }
        let analyze = || {
            let result = self.analyze(x, &speech, history);
            (result, begin.elapsed().as_secs_f64())
        };
        let decode = |indices: &[usize]| {
            let decoder_time = Instant::now();
            let tracks = self.decode_group(indices, x, streaming && self.config.native_live);
            (tracks, decoder_time.elapsed().as_secs_f64())
        };
        let duration = sec(x.len());
        let speech_s = sec(speech.len());
        let always = self.config.v2 || self.config.full;
        // In fixed full mode identification and decoding can run together.
        let fixed = always && self.config.top_k == self.tracks.len() && self.config.workers > 1;
        let (((prior, windows, ordered), detect_s), ready) = self.pool.install(|| {
            if fixed {
                let indices: Vec<_> = (0..self.tracks.len()).collect();
                let (decoded, ranking) = rayon::join(|| decode(&indices), analyze);
                (ranking, Some(decoded))
            } else {
                (analyze(), None)
            }
        });
        let mut codes: Vec<_> = ordered
            .iter()
            .map(|&i| self.tracks[i].code.clone())
            .collect();
        let shortlist = codes.clone();
        let take = |p: &[f64]| -> Vec<f64> { ordered.iter().map(|&i| p[i]).collect() };
        let mut prior = take(&prior);
        let mut windows: Vec<_> = windows
            .into_iter()
            .map(|w| Window {
                probs: take(&w.probs),
                ..w
            })
            .collect();
        let signals = router::signals(&codes, &prior, &windows, history, &self.config.prefer);
        let evidence = codes.iter().cloned().zip(signals.iter().copied()).collect();
        let (n, mut route) = if always {
            (codes.len(), if self.config.v2 { "v2" } else { "full" })
        } else {
            router::first_pass(&signals, history.challenge())
        };
        let (mut tracks, mut decode_s) = if let Some((res, elapsed)) = ready {
            let mut all = res?;
            (
                ordered
                    .iter()
                    .map(|&i| std::mem::take(&mut all[i]))
                    .collect::<Vec<_>>(),
                elapsed,
            )
        } else {
            let (res, elapsed) = self.pool.install(|| decode(&ordered[..n]));
            (res?, elapsed)
        };
        // A weak first transcript releases all remaining candidates, never
        // re-running the initial recognizer. The original PCM is still available.
        if n < ordered.len() && !router::validate(&tracks[0], duration, speech_s) {
            let (res, elapsed) = self.pool.install(|| decode(&ordered[n..]));
            tracks.extend(res?);
            decode_s += elapsed;
            route = "retry";
        }
        codes.truncate(tracks.len());
        prior.truncate(tracks.len());
        for w in &mut windows {
            w.probs.truncate(tracks.len());
        }
        let result = router::decide(
            &codes,
            &tracks,
            &windows,
            &signals[..tracks.len()],
            duration,
            speech_s,
            self.config.v2,
        );
        let words = result.words;
        let spans = result.spans;
        let map = |p: &[f64]| -> Probabilities {
            codes
                .iter()
                .cloned()
                .zip(p.iter().copied().map(round5))
                .collect()
        };
        let trace = Trace {
            selected: codes.clone(),
            shortlist,
            evidence,
            route,
            policy: result.policy,
            uncertain: result.uncertain,
            suppressed: result.suppressed,
            speech_s: sec(speech.len()),
            spans,
            prior: map(&prior),
            windows: windows
                .iter()
                .map(|w| Scores {
                    start: w.start,
                    end: w.end,
                    scores: map(&w.probs),
                })
                .collect(),
            detect_s,
            decode_s,
            ..Default::default()
        };
        Ok(Block {
            words,
            candidates: codes.into_iter().zip(tracks).collect(),
            trace,
        })
    }

    pub fn transcribe_file(&self, path: &Path, streaming: bool) -> Result<Transcript, String> {
        self.transcribe_from(streaming, path.to_string_lossy().into_owned(), |sink| {
            crate::audio::decode(path, sink)
        })
    }

    fn transcribe_from(
        &self,
        streaming: bool,
        input: String,
        feed: impl FnOnce(&mut dyn FnMut(&[f32]) -> Result<(), String>) -> Result<(), String>,
    ) -> Result<Transcript, String> {
        let mut total = 0_usize;
        let mut compute = std::time::Duration::ZERO;
        let mut words = vec![];
        let mut candidates = Tracks::new();
        let mut blocks = vec![];
        let mut collect = |part: Block| {
            stitch(&mut words, part.words);
            for (code, ws) in part.candidates {
                stitch(candidates.entry(code).or_default(), ws);
            }
            blocks.push(part.trace);
        };
        let mut session = Stream::for_mode(self, streaming);
        // Preserve recognition timings separately from file I/O and resampling.
        feed(&mut |samples| {
            let start = Instant::now();
            total += samples.len();
            session.push(samples, &mut collect)?;
            compute += start.elapsed();
            Ok(())
        })?;
        if total == 0 {
            return Err("No audio samples".into());
        }
        let start = Instant::now();
        session.finish(&mut collect)?;
        let text = merge::format_words(&words);
        let seconds = (compute + start.elapsed()).as_secs_f64();
        Ok(Transcript {
            input,
            text,
            words,
            candidates,
            blocks,
            config: self.config.clone(),
            mode: if streaming { "streaming" } else { "file" },
            decoder: if streaming && self.config.native_live {
                "native_session"
            } else {
                "windowed_file"
            },
            timing: Timing {
                seconds,
                audio_seconds: sec(total),
                rtf: seconds / sec(total),
            },
        })
    }
}

fn trim(mut b: Block, offset: usize, lo: usize, hi: usize) -> Block {
    let take = |words: &mut Vec<Word>| {
        words.retain_mut(|w| {
            let center = merge::center(w) * RATE as f64 + offset as f64;
            if center < lo as f64 || center >= hi as f64 {
                return false;
            }
            w.start = round5(w.start + sec(offset));
            w.end = round5(w.end + sec(offset));
            true
        });
    };
    take(&mut b.words);
    for ws in b.candidates.values_mut() {
        take(ws);
    }
    b.trace.offset_s = sec(offset);
    b.trace.keep_start_s = sec(lo);
    b.trace.keep_end_s = sec(hi);
    b
}

fn stitch(out: &mut Vec<Word>, words: Vec<Word>) {
    for (i, w) in words.into_iter().enumerate() {
        merge::append_timed(out, w, i == 0);
    }
}

/// Bounded PCM. Use the original ownership intervals and context for each mode.
pub struct Stream<'a> {
    engine: &'a Engine,
    live: bool,
    step: usize,
    pad: usize,
    samples: Vec<f32>,
    offset: usize,
    next: usize,
    history: History,
    last: Option<Word>,
}

impl<'a> Stream<'a> {
    pub fn new(engine: &'a Engine) -> Self {
        Self::for_mode(engine, true)
    }
    fn for_mode(engine: &'a Engine, live: bool) -> Self {
        let (step, pad) = if live {
            (LIVE_STEP, LIVE_PAD)
        } else {
            (FILE_STEP, FILE_PAD)
        };
        Self {
            engine,
            live,
            step,
            pad,
            samples: Vec::with_capacity(step + 2 * pad),
            offset: 0,
            next: 0,
            history: History::default(),
            last: None,
        }
    }
    fn emit(&mut self, stop: usize) -> Result<Block, String> {
        let end = (stop + self.pad - self.offset).min(self.samples.len());
        let b = self
            .engine
            .chunk(&self.samples[..end], self.live, &mut self.history)?;
        let mut part = trim(b, self.offset, self.next, stop);
        if self.live && !self.engine.config.v2 {
            merge::remove_boundary_echo(self.last.as_ref(), &mut part.words, sec(self.next));
            self.last = part.words.last().cloned();
        }
        if part.trace.speech_s > 0. {
            self.history.observe(&part.words, !part.trace.uncertain);
        }
        let skip = stop.saturating_sub(self.pad + self.offset);
        self.samples.drain(..skip);
        self.offset += skip;
        self.next = stop;
        Ok(part)
    }
    pub fn push(&mut self, mut data: &[f32], mut consume: impl FnMut(Block)) -> Result<(), String> {
        if data.iter().any(|s| !s.is_finite() || s.abs() > 1.) {
            return Err("Expected normalized finite mono audio".into());
        }
        while !data.is_empty() {
            let need = self.next + self.step + self.pad - self.offset - self.samples.len();
            let take = data.len().min(need);
            self.samples.extend_from_slice(&data[..take]);
            data = &data[take..];
            if take == need {
                consume(self.emit(self.next + self.step)?);
            }
        }
        Ok(())
    }
    pub fn finish(mut self, mut consume: impl FnMut(Block)) -> Result<(), String> {
        let end = self.offset + self.samples.len();
        // Streaming owns a single tail. File mode must split again when the
        // last partial interval is shorter than its right context.
        while self.next < end {
            let stop = if self.live {
                end
            } else {
                (self.next + self.step).min(end)
            };
            consume(self.emit(stop)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            languages: None,
            workers: 3,
            cache_packs: 3,
            top_k: 3,
            use_m4a: false,
            native_live: false,
            exhaustive: false,
            prefer: vec![],
            full: false,
            v2: false,
        }
    }
    fn assets() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets")
    }
    #[test]
    fn catalog_includes_all_stock_packs() {
        let e = Engine::new(
            &assets(),
            Config {
                exhaustive: true,
                ..config()
            },
        )
        .unwrap();
        assert_eq!(catalog().len(), 75);
        assert_eq!(e.tracks.len(), 76);
        assert_eq!(e.packs.len(), 38);
        for pack in e.packs {
            assert!(assets().join(format!("{}.tzf", pack.name)).is_file());
        }
    }
    #[test]
    fn reject_bad_options() {
        for cache_packs in [0, 40] {
            assert!(
                Engine::new(
                    &assets(),
                    Config {
                        cache_packs,
                        ..config()
                    }
                )
                .is_err()
            );
        }
        assert!(
            Engine::new(
                &assets(),
                Config {
                    workers: 0,
                    ..config()
                }
            )
            .is_err()
        );
        assert!(
            Engine::new(
                &assets(),
                Config {
                    languages: Some(vec!["unknown".into()]),
                    ..config()
                }
            )
            .is_err()
        );
    }
    #[test]
    fn end_window_threshold() {
        assert_eq!(intervals(100), [(0, 100)]);
        assert_eq!(intervals(WINDOW + 2880), [(0, WINDOW)]);
        assert_eq!(
            intervals(WINDOW + 2881),
            [(0, WINDOW), (2881, WINDOW + 2881)]
        );
    }
    #[test]
    fn silence_uses_no_recognizers_and_flushes_tail_once() {
        let e = Engine::new(&assets(), config()).unwrap();
        let mut s = Stream::new(&e);
        let mut times = vec![];
        let mut observe = |b: Block| {
            assert!(b.words.is_empty() && b.trace.selected.is_empty());
            times.push((b.trace.keep_start_s, b.trace.keep_end_s));
        };
        for _ in 0..55 {
            s.push(&[0.; 3200], &mut observe).unwrap();
            assert!(s.samples.len() <= LIVE_STEP + 2 * LIVE_PAD);
        }
        s.finish(&mut observe).unwrap();
        assert_eq!(times, [(0., 4.), (4., 8.), (8., 11.)]);
        assert_eq!(e.cache_stats().peak, 0);
        assert!(Stream::new(&e).push(&[f32::NAN], |_| {}).is_err());
        assert!(e.transcribe_from(false, String::new(), |_| Ok(())).is_err());
    }

    #[test]
    fn file_tail_respects_original_cuts_and_bounded_buffer() {
        let e = Engine::new(&assets(), config()).unwrap();
        let mut session = Stream::for_mode(&e, false);
        let mut times = vec![];
        let mut collect = |part: Block| {
            times.push((
                part.trace.offset_s,
                part.trace.keep_start_s,
                part.trace.keep_end_s,
            ))
        };
        let cap = session.samples.capacity();
        session
            .push(&vec![0.; FILE_STEP * 3 + 6400], &mut collect)
            .unwrap();
        assert_eq!(session.samples.capacity(), cap);
        session.finish(&mut collect).unwrap();
        assert_eq!(
            times,
            [
                (0., 0., 12.),
                (10.5, 12., 24.),
                (22.5, 24., 36.),
                (34.5, 36., 36.4)
            ]
        );
        assert_eq!(e.cache_stats().peak, 0);
    }
}
