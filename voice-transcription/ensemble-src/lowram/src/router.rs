//! Language-neutral routing. No references, filenames or model-specific scores
//! are inputs to the decision. Confidence here is a heuristic, not a posterior.
use crate::merge::{self, Span, Window, Word};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Default)]
pub struct History {
    weights: HashMap<String, f64>,
    blocks: usize,
}

impl History {
    pub fn tick(&mut self) {
        self.weights.retain(|_, x| {
            *x *= 0.55;
            *x > 0.03
        });
    }

    pub fn observe(&mut self, words: &[Word], accepted: bool) {
        self.blocks += 1;
        if !accepted {
            return;
        }
        // Use time, not counts: scripts and tokenizers differ in word granularity.
        let mut evidence: HashMap<&str, f64> = HashMap::new();
        for w in words {
            if let Some(c) = w.source.as_deref() {
                *evidence.entry(c).or_default() += (w.end - w.start).clamp(0.04, 1.0);
            }
        }
        let total = evidence.values().sum::<f64>();
        if total < 0.4 {
            return;
        }
        for (code, duration) in evidence {
            let weight = self.weights.entry(code.to_owned()).or_default();
            *weight = (*weight + 0.70 * duration / total).min(1.);
        }
    }
    pub fn support(&self, code: &str) -> f64 {
        self.weights.get(code).copied().unwrap_or_default()
    }
    pub fn challenge(&self) -> bool {
        self.blocks % 5 == 4
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Signal {
    pub prior: f64,
    pub peak: f64,
    pub wins: f64,
    pub sustained: bool,
    pub history: f64,
    pub preferred: bool,
}

pub fn signals(
    codes: &[String],
    prior: &[f64],
    windows: &[Window],
    history: &History,
    preferred: &[String],
) -> Vec<Signal> {
    let mut result: Vec<_> = codes
        .iter()
        .zip(prior)
        .map(|(code, &p)| Signal {
            prior: p,
            peak: 0.,
            wins: 0.,
            sustained: false,
            history: history.support(code),
            preferred: preferred.contains(code),
        })
        .collect();
    let mut previous = None;
    for w in windows {
        let mut win = 0;
        for (i, &p) in w.probs.iter().enumerate() {
            result[i].peak = result[i].peak.max(p);
            if p > w.probs[win] {
                win = i;
            }
        }
        if w.probs[win] >= 0.1 {
            result[win].wins += 1. / windows.len() as f64;
        }
        let strong = w.probs[win] >= 0.5;
        if let Some((j, start)) = previous {
            if strong && j == win && w.start - start <= 0.65 {
                result[win].sustained = true;
            }
        }
        previous = if strong { Some((win, w.start)) } else { None };
    }
    result
}

pub fn first_pass(signals: &[Signal], periodic: bool) -> (usize, &'static str) {
    let n = signals.len();
    if n == 1 {
        return (1, "single");
    }
    if periodic {
        return (n, "challenge");
    }
    let lead = signals[0];
    let rivals = &signals[1..];
    let second = rivals.iter().map(|s| s.prior).fold(0., f64::max);
    if rivals.iter().any(|s| {
        s.sustained
            || s.peak >= 0.70
            || (s.preferred || s.history >= 0.30) && (s.prior >= 0.10 || s.peak >= 0.25)
    }) {
        return (n, "switch");
    }
    if lead.prior >= 0.62
        && lead.prior - second >= 0.36
        && lead.wins >= 0.40
        && rivals.iter().all(|s| s.peak < 0.60)
    {
        return (1, "primary");
    }
    if n > 2
        && lead.prior >= 0.35
        && lead.prior >= second
        && lead.wins >= 0.25
        && signals[2..]
            .iter()
            .all(|s| s.prior <= 0.08 && s.peak < 0.35)
    {
        return (2, "pair");
    }
    (n, "parallel")
}

// The same grid and timing uncertainty as V2 fusion.
fn coverage(words: &[Word], duration: f64) -> f64 {
    let bins = (duration * 10.).ceil().max(1.) as usize;
    let hits = (0..bins)
        .filter(|&i| {
            let t = (i as f64 + 0.5) / 10.;
            words
                .iter()
                .any(|w| w.start - 0.20 <= t && t <= w.end + 0.25)
        })
        .count();
    hits as f64 / bins as f64
}

fn lexical(words: &[Word]) -> bool {
    words
        .iter()
        .any(|w| w.text.chars().any(char::is_alphanumeric))
}

// Only flag a severe within-track warning. Raw scores from distinct models
// and tokenizers are never ranked against one another.
fn weak_tokens(words: &[Word]) -> bool {
    let (mut n, mut total) = (0, 0.);
    for word in words {
        if let (Some(p), Some(k)) = (word.token_logp, word.token_count) {
            n += k;
            total += p * k as f64;
        }
    }
    n >= 3 && total / (n as f64) < -2.
}

pub fn validate(words: &[Word], duration: f64, speech: f64) -> bool {
    lexical(words)
        && !weak_tokens(words)
        && coverage(words, duration) >= 0.68 * (speech / duration).clamp(0.55, 1.)
        && !(words.len() >= 4
            && words
                .windows(4)
                .any(|q| q.iter().all(|w| w.text == q[0].text)))
}

pub struct Decision {
    pub words: Vec<Word>,
    pub spans: Vec<Span>,
    pub policy: &'static str,
    pub uncertain: bool,
    pub suppressed: bool,
}

// Two recognizers can describe the same utterance in different orthographies.
// Require a monotone, one-to-one timing match. A soft preference can then
// resolve an ambiguous single-source reading, never erase a detected switch.
fn aligned(a: &[Word], b: &[Word]) -> bool {
    if a.len().min(b.len()) < 4 {
        return false;
    }
    let (mut i, mut j, mut matches) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let delta = merge::center(&a[i]) - merge::center(&b[j]);
        if delta.abs() <= 0.16 {
            matches += 1;
            i += 1;
            j += 1;
        } else if delta < 0. {
            i += 1;
        } else {
            j += 1;
        }
    }
    matches * 5 >= 4 * a.len().max(b.len())
}

pub fn decide(
    codes: &[String],
    tracks: &[Vec<Word>],
    windows: &[Window],
    signals: &[Signal],
    duration: f64,
    speech: f64,
    baseline: bool,
) -> Decision {
    let priors: Vec<_> = signals.iter().map(|s| s.prior).collect();
    let (words, spans) = merge::fuse(codes, tracks, windows, &priors, duration);
    let mut choice = Decision {
        words,
        spans,
        policy: "fusion",
        uncertain: false,
        suppressed: false,
    };
    if baseline {
        choice.policy = "v2";
        return choice;
    }
    if choice.words.is_empty() {
        choice.policy = "no_text";
        choice.uncertain = true;
        return choice;
    }
    let best_prior = priors.iter().copied().fold(0., f64::max);
    let peak = signals.iter().map(|s| s.peak).fold(0., f64::max);
    // A brief VAD response alone should never silence an utterance. Require
    // diffuse language evidence and no agreement from a second recognizer.
    let agree = tracks.iter().enumerate().any(|(i, a)| {
        a.iter().any(|w| {
            w.text.chars().filter(|c| c.is_alphanumeric()).count() >= 2
                && tracks[..i]
                    .iter()
                    .flatten()
                    .any(|t| t.text == w.text && (merge::center(t) - merge::center(w)).abs() < 0.32)
        })
    });
    if !agree
        && duration >= 2.
        && speech / duration < 0.28
        && best_prior < 0.18
        && peak < 0.18
        && choice.words.len() <= 2
    {
        choice.words.clear();
        choice.spans.clear();
        choice.policy = "weak_activity";
        choice.suppressed = true;
        choice.uncertain = true;
        return choice;
    }
    let ambiguous = signals.iter().filter(|s| s.prior >= 0.10).count() >= 2 || best_prior < 0.40;
    let fragmented = choice
        .words
        .iter()
        .any(|w| w.source != choice.words[0].source);
    let mut winner = None;
    let mut score = 0.;
    for (i, (s, track)) in signals.iter().zip(tracks).enumerate() {
        if !lexical(track) || weak_tokens(track) {
            continue;
        }
        let cov = coverage(track, duration);
        let hint = if s.preferred { 0.40 } else { 0. } + 0.18 * s.history;
        let evidence = if ambiguous { s.prior + hint } else { s.prior };
        if cov >= 0.80
            && evidence >= 0.25
            && (s.prior >= 0.08 || s.peak >= 0.25)
            && evidence * cov > score
        {
            winner = Some(i);
            score = evidence * cov;
        }
    }
    if let Some(i) = winner {
        let s = signals[i];
        let rivals = signals
            .iter()
            .enumerate()
            .any(|(j, r)| i != j && !tracks[j].is_empty() && (r.sustained || r.peak >= 0.9));
        let supported = ambiguous && (s.preferred || s.history > 0.12) && s.prior < best_prior;
        let aligned_preference = s.preferred
            && supported
            && !fragmented
            && best_prior < 0.65
            && peak < 0.80
            && s.prior >= 0.10
            && aligned(&tracks[i], &choice.words);
        if ((fragmented || supported) && !rivals) || aligned_preference {
            let (ws, regions) =
                merge::fuse(&codes[i..=i], &tracks[i..=i], &[], &priors[i..=i], duration);
            choice.words = ws;
            choice.spans = regions;
            choice.policy = if supported { "context" } else { "coverage" };
        }
    }
    choice.uncertain = best_prior < 0.35
        || !validate(&choice.words, duration, speech)
        || (ambiguous && signals.iter().filter(|s| s.prior >= 0.2).count() > 1);
    choice
}

#[cfg(test)]
mod tests {
    use super::*;
    fn s(prior: f64) -> Signal {
        Signal {
            prior,
            wins: prior,
            peak: prior,
            sustained: false,
            history: 0.,
            preferred: false,
        }
    }
    fn word(c: &str, t: &str, start: f64, end: f64) -> Word {
        Word {
            source: Some(c.to_string()),
            text: t.into(),
            start,
            end,
            ..Default::default()
        }
    }
    #[test]
    fn primary_pair_and_all_are_distinct() {
        assert_eq!(first_pass(&[s(0.8), s(0.1), s(0.05)], false).0, 1);
        assert_eq!(first_pass(&[s(0.45), s(0.3), s(0.05)], false).0, 2);
        assert_eq!(first_pass(&[s(0.35), s(0.3), s(0.2)], false).0, 3);
        assert_eq!(first_pass(&[s(0.95), s(0.02), s(0.01)], true).0, 3);
    }
    #[test]
    fn local_switch_overrides_a_global_leader() {
        let codes = vec!["a".into(), "b".into()];
        let windows = vec![
            Window {
                start: 0.,
                end: 1.6,
                probs: vec![0.1, 0.75],
            },
            Window {
                start: 0.55,
                end: 2.15,
                probs: vec![0.2, 0.6],
            },
        ];
        let sig = signals(&codes, &[0.93, 0.04], &windows, &History::default(), &[]);
        assert!(sig[1].sustained);
        assert_eq!(first_pass(&sig, false), (2, "switch"));
    }
    #[test]
    fn session_state_is_bounded_and_decays() {
        let mut state = History::default();
        for _ in 0..4 {
            state.tick();
            state.observe(&[word("a", "word", 0., 1.)], true);
        }
        assert!(state.challenge());
        assert_eq!(state.support("a"), 1.);
        assert_eq!(History::default().support("a"), 0.);
        for _ in 0..8 {
            state.tick();
        }
        assert_eq!(state.support("a"), 0.);
        state.observe(&[word("b", "word", 0., 1.)], false);
        assert_eq!(state.support("b"), 0.);
    }
    #[test]
    fn trigger_retry_for_incomplete_or_weak_initial_track() {
        assert!(!validate(&[], 2., 1.8));
        let mut t = word("a", "hello", 0.1, 1.8);
        assert!(validate(std::slice::from_ref(&t), 2., 1.8));
        assert!(!validate(std::slice::from_ref(&t), 8., 7.8));
        t.token_count = Some(4);
        t.token_logp = Some(-3.);
        assert!(!validate(&[t], 2., 1.8));
    }
    #[test]
    fn short_clear_words_survive_diffuse_noise_guard() {
        let codes = vec!["x".to_owned()];
        let tracks = vec![vec![word("x", "test", 1., 1.3)]];
        let choose = |p, base| decide(&codes, &tracks, &[], &[s(p)], 5., 0.8, base);
        assert!(!choose(0.80, false).words.is_empty());
        assert!(choose(0.05, false).suppressed);
        assert!(!choose(0.05, true).words.is_empty());
    }
    #[test]
    fn a_soft_preference_is_limited_to_ambiguous_intervals() {
        let codes = vec!["x".to_owned(), "y".into()];
        let tracks = vec![
            vec![word("x", "hello", 0., 1.)],
            vec![word("y", "hola", 0., 1.)],
        ];
        let mut second = s(0.26);
        second.preferred = true;
        let choose = |p, q| decide(&codes, &tracks, &[], &[s(p), q], 1., 1., false);
        assert_eq!(choose(0.5, second).words[0].text, "hola");
        second.prior = 0.01;
        assert_eq!(choose(0.96, second).words[0].text, "hello");
    }
    #[test]
    fn preference_can_break_an_aligned_single_source_tie() {
        let codes = vec!["a".into(), "b".into()];
        let mut a = s(0.56);
        a.sustained = true;
        let mut b = s(0.28);
        b.preferred = true;
        let tracks: Vec<_> = ["a", "b"]
            .iter()
            .map(|name| {
                (0..5)
                    .map(|i| word(name, name, i as f64, i as f64 + 0.85))
                    .collect::<Vec<_>>()
            })
            .collect();
        let pick = |a, b| decide(&codes, &tracks, &[], &[a, b], 5., 5., false);
        assert_eq!(pick(a, b).policy, "context");
        b.preferred = false;
        assert_eq!(pick(a, b).policy, "fusion");
        b.preferred = true;
        a.peak = 0.95;
        assert_eq!(pick(a, b).policy, "fusion");
        assert!(!aligned(&tracks[0], &tracks[1][2..]));
    }

    #[test]
    fn sustained_real_switch_survives_coverage_override() {
        let codes = vec!["x".into(), "y".into()];
        let tracks = vec![
            vec![word("x", "hello", 0., 1.), word("x", "friend", 1., 2.)],
            vec![word("y", "hola", 1., 2.)],
        ];
        let windows = vec![
            Window {
                start: 0.,
                end: 1.,
                probs: vec![0.99, 0.],
            },
            Window {
                start: 1.,
                end: 2.,
                probs: vec![0., 0.99],
            },
        ];
        let mut second = s(0.25);
        second.sustained = true;
        let choice = decide(&codes, &tracks, &windows, &[s(0.7), second], 2., 2., false);
        assert_eq!(merge::format_words(&choice.words), "hello hola");
    }
}
