//! Timestamp-based fusion of independent TinyASR recognizers.
//! Keep the score arithmetic in f64 and preserve candidate order on ties.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub join: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_logp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    pub source: String,
}

#[derive(Clone, Debug)]
pub struct Window {
    pub start: f64,
    pub end: f64,
    pub probs: Vec<f64>,
}

// NFC case folding for matching. Transcript spelling always comes from the decoder.
fn key(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for (ch, _) in text.nfc() {
        // Uppercase followed by lowercase expands multi-character folds, including
        // ligatures and Greek iota subscripts. Handle the non-round-tripping folds.
        match ch {
            'ı' => result.push(ch),
            'ẞ' => result.push_str("ss"),
            '\u{13a0}'..='\u{13fd}' | '\u{ab70}'..='\u{abbf}' => {
                result.extend(ch.to_uppercase());
            }
            _ => result.extend(
                ch.to_uppercase()
                    .flat_map(char::to_lowercase)
                    .filter(|c| c.is_letter() || c.is_mark() || c.is_number()),
            ),
        }
    }
    result
}

pub fn format_words(words: &[Word]) -> String {
    let mut result = String::new();
    for word in words {
        let text = word.text.trim();
        let Some(first) = text.chars().next() else {
            continue;
        };
        if !result.is_empty() && !word.join && !",.!?;:।。？，、".contains(first) {
            result.push(' ');
        }
        result.push_str(text);
    }
    result
}

pub fn center(word: &Word) -> f64 {
    (word.start + word.end) * 0.5
}

// The same word can straddle a stream boundary as two tiny pieces.
// Never collapse ordinary repetitions wholly inside a window.
pub fn remove_boundary_echo(last:Option<&Word>,words:&mut Vec<Word>,at:f64) {
    if let (Some(prev),Some(next))=(last,words.first()) {
        if prev.source==next.source && (prev.end-at).abs()<0.015 &&
            (next.start-at).abs()<0.065 && prev.end-prev.start<=0.055 &&
            key(&prev.text).chars().count()>=3 && key(&prev.text)==key(&next.text){
            words.remove(0);
        }
    }
}

pub fn append_timed(out: &mut Vec<Word>, mut word: Word, seam: bool) {
    while let Some(prev) = out.last_mut() {
        if !seam && word.source == prev.source {
            break;
        }
        let overlap = prev.end - word.start;
        if (overlap > 0.0 || center(&word) - center(prev) < 0.10)
            && key(&word.text) == key(&prev.text)
        {
            return;
        }
        let shorter = (prev.end - prev.start).min(word.end - word.start);
        if overlap > (0.5 * shorter).max(0.015) {
            if word.support.unwrap_or_default() <= prev.support.unwrap_or_default() {
                return;
            }
            // A stronger word may cover several weaker words at the seam.
            out.pop();
            continue;
        }
        if overlap > 0.0 {
            let midpoint = (prev.end + word.start) * 0.5;
            prev.end = midpoint;
            word.start = midpoint;
        }
        break;
    }
    out.push(word);
}

/// Row-major scores, one row per 100 ms time bin. The active columns refer
/// back to the original selected-language indices, even after empty decodes.
fn evidence(
    active: &[usize],
    tracks: &[Vec<Word>],
    windows: &[Window],
    prior: &[f64],
    count: usize,
) -> Vec<f64> {
    let n = active.len();
    let mut scores = vec![0.0; count * n];
    let grid: Vec<_> = (0..count).map(|j| (j as f64 + 0.5) / 10.0).collect();
    for (&time, row) in grid.iter().zip(scores.chunks_exact_mut(n)) {
        let mut norm = 0.0;
        for win in windows {
            let radius = ((win.end - win.start) * 0.52).max(0.45);
            let midpoint = (win.start + win.end) * 0.5;
            let kernel = (1.0 - (time - midpoint).abs() / radius).max(0.0);
            if kernel > 0.0 {
                norm += kernel;
                for (weight, &idx) in row.iter_mut().zip(active) {
                    *weight += kernel * win.probs[idx];
                }
            }
        }
        for (weight, &idx) in row.iter_mut().zip(active) {
            let p = if norm < 1e-5 {
                prior[idx]
            } else {
                0.80 * (*weight / norm) + 0.20 * prior[idx]
            };
            *weight = (0.018 + p).ln();
        }
    }

    let mut tokens: HashMap<String, Vec<(usize, &Word)>> = HashMap::new();
    for (column, &idx) in active.iter().enumerate() {
        for word in &tracks[idx] {
            tokens
                .entry(key(&word.text))
                .or_default()
                .push((column, word));
        }
    }
    let mut covered = vec![false; scores.len()];
    for (token, occurrences) in tokens {
        for &(column, word) in &occurrences {
            let agrees = !token.is_empty()
                && occurrences
                    .iter()
                    .any(|&(other, w)| other != column && (center(word) - center(w)).abs() < 0.32);
            // Include both endpoints. A word may have only one emission frame.
            let begin = grid.partition_point(|&t| t < word.start - 0.20);
            let end = grid.partition_point(|&t| t <= word.end + 0.25);
            for j in begin..end {
                covered[j * n + column] = true;
                if agrees {
                    scores[j * n + column] += 0.17;
                }
            }
        }
    }
    for (row, mask) in scores.chunks_exact_mut(n).zip(covered.chunks_exact(n)) {
        if mask.contains(&true) {
            for (score, &spoken) in row.iter_mut().zip(mask) {
                if !spoken {
                    *score -= 1.55;
                }
            }
        }
    }
    scores
}

fn argmax(row: &[f64]) -> usize {
    // NumPy's argmax chooses the first language among equally likely tracks.
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}

fn best_path(scores: &[f64], n: usize) -> Vec<usize> {
    // One transition cost for every pair permits O(bins * candidates) Viterbi.
    let mut state = scores[..n].to_vec();
    let mut parents = vec![0; scores.len()];
    for j in 1..scores.len() / n {
        let leader = argmax(&state);
        let switch = state[leader] - 4.8;
        for (i, val) in state.iter_mut().enumerate() {
            let idx = j * n + i;
            parents[idx] = if *val < switch { leader } else { i };
            *val = scores[idx] + val.max(switch);
        }
    }
    let mut path = vec![0; scores.len() / n];
    let mut winner = argmax(&state);
    for j in (0..path.len()).rev() {
        path[j] = winner;
        winner = parents[j * n + winner];
    }
    path
}

pub fn fuse(
    codes: &[String],
    tracks: &[Vec<Word>],
    windows: &[Window],
    prior: &[f64],
    duration: f64,
) -> (Vec<Word>, Vec<Span>) {
    let active: Vec<_> = (0..tracks.len())
        .filter(|&i| !tracks[i].is_empty())
        .collect();
    if active.is_empty() {
        return (vec![], vec![]);
    }
    let count = ((duration * 10.0).ceil() as usize).max(1);
    let scores = evidence(&active, tracks, windows, prior, count);
    let path = best_path(&scores, active.len());
    let mut spans = Vec::new();
    let mut start = 0;
    for j in 1..=path.len() {
        if j == path.len() || path[j] != path[start] {
            spans.push(Span {
                start: start as f64 / 10.0,
                end: duration.min(j as f64 / 10.0),
                source: codes[active[path[start]]].clone(),
            });
            start = j;
        }
    }
    let mut selected = Vec::new();
    for (column, &idx) in active.iter().enumerate() {
        for word in &tracks[idx] {
            let bucket = ((center(word) * 10.0) as usize).min(count - 1);
            if path[bucket] == column {
                let mut chosen = word.clone();
                chosen.source = Some(codes[idx].clone());
                let score = scores[bucket * active.len() + column];
                // Decimal round-to-even, including ties near binary boundaries.
                chosen.support = Some(format!("{score:.4}").parse().expect("finite score"));
                selected.push(chosen);
            }
        }
    }
    selected.sort_by(|a, b| center(a).total_cmp(&center(b)));
    let mut words = Vec::with_capacity(selected.len());
    for word in selected {
        append_timed(&mut words, word, false);
    }
    (words, spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start: f64, text: &str) -> Word {
        Word {
            text: text.into(),
            start,
            end: start + 0.30,
            ..Word::default()
        }
    }

    #[test]
    fn three_spans_match_reference_path_and_scores() {
        let tracks = [
            ["आज", "मेरी", "बैठक", "लाइव", "अभी", "है।"],
            ["aj", "merry", "meeting", "live", "a bee", "hey"],
        ]
        .map(|words| {
            words
                .into_iter()
                .enumerate()
                .map(|(i, s)| word(i as f64 + 0.10, s))
                .collect::<Vec<_>>()
        });
        let windows: Vec<_> = [0.01, 0.01, 0.99, 0.99, 0.01, 0.01]
            .into_iter()
            .enumerate()
            .map(|(i, p)| Window {
                start: i as f64,
                end: (i + 1) as f64,
                probs: vec![1.0 - p, p],
            })
            .collect();
        let (out, spans) = fuse(
            &["hi".into(), "en".into()],
            &tracks,
            &windows,
            &[0.55, 0.45],
            6.0,
        );
        assert_eq!(format_words(&out), "आज मेरी meeting live अभी है।");
        let path: Vec<_> = spans
            .iter()
            .map(|s| (s.source.as_str(), s.start, s.end))
            .collect();
        assert_eq!(
            path,
            vec![("hi", 0.0, 2.0), ("en", 2.0, 4.0), ("hi", 4.0, 6.0)]
        );
        assert_eq!(out[0].support, Some(-0.0834));
        assert_eq!(out[2].support, Some(-0.1054));
    }

    #[test]
    fn empty_candidates_do_not_change_indices_or_override_mixed_output() {
        let tracks = [
            vec![],
            vec![word(0.0, "ఆఫీసు"), word(0.35, "meeting"), word(0.70, "ఉంది")],
        ];
        let (words, spans) = fuse(&["en".into(), "te".into()], &tracks, &[], &[0.9, 0.1], 1.0);
        assert_eq!(format_words(&words), "ఆఫీసు meeting ఉంది");
        assert_eq!(spans[0].source, "te");
        assert_eq!(words[1].support, Some(-2.1371));
        let (words, spans) = fuse(&["hi".into()], &[vec![]], &[], &[1.0], 1.0);
        assert!(words.is_empty() && spans.is_empty());
    }

    #[test]
    fn tied_scores_prefer_first_candidate_and_include_agreement_bonus() {
        let tracks = [vec![word(0.1, "Singh")], vec![word(0.1, "singh")]];
        let (out, spans) = fuse(&["hi".into(), "en".into()], &tracks, &[], &[0.5, 0.5], 1.04);
        assert_eq!(format_words(&out), "Singh");
        assert_eq!(spans[0].source, "hi");
        assert_eq!(spans[0].end, 1.04);
        assert_eq!(out[0].support, Some(-0.4878));
    }

    #[test]
    fn repeated_words_and_joined_punctuation() {
        let mut out = vec![word(0.0, "yes")];
        append_timed(&mut out, word(0.09, "Yes"), true);
        append_timed(&mut out, word(0.46, "yes"), false);
        append_timed(&mut out, word(1.0, "."), false);
        assert_eq!(format_words(&out), "yes yes.");
        let joined = Word {
            join: true,
            ..word(0.31, "は")
        };
        assert_eq!(
            format_words(&[word(0.0, "私"), joined, word(0.7, "。")]),
            "私は。"
        );
    }

    #[test]
    fn overlap_is_split_or_replaced_by_support() {
        let mut out = vec![word(0.0, "one")];
        append_timed(&mut out, word(0.26, "second"), true);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].end, out[1].start);
        let stronger = Word {
            support: Some(0.3),
            ..word(0.29, "two")
        };
        append_timed(&mut out, stronger, true);
        assert_eq!(format_words(&out), "one two");
        append_timed(&mut out, word(0.3, "three"), true);
        assert_eq!(format_words(&out), "one two");
    }

    #[test]
    fn unicode_agreement_preserves_combining_marks() {
        assert_eq!(key("Straẞe!"), "strasse");
        assert_eq!(key("ςΣ"), "σσ");
        assert_eq!(key("ı"), "ı");
        assert_eq!(key(" CAFÉ."), key("cafe\u{301}"));
        assert_eq!(key("है।"), "है");
        assert_ne!(key("కి"), key("క"));
    }

    #[test]
    fn streaming_echo_only_at_a_clipped_boundary() {
        let mut prior=word(7.96,"left");prior.end=8.;
        let mut next=vec![word(8.04,"left"),word(8.24,"it")];
        remove_boundary_echo(Some(&prior),&mut next,8.);
        assert_eq!(format_words(&next),"it");
        prior.start=7.8;
        let mut next=vec![word(8.04,"left")];
        remove_boundary_echo(Some(&prior),&mut next,8.);
        assert_eq!(next.len(),1);
    }
    #[test]
    fn native_word_json_omits_metadata_when_absent() {
        let json = serde_json::json!({"text":"hello", "start":0.0, "end":0.25});
        let w: Word = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(w).unwrap(), json);
    }
}
