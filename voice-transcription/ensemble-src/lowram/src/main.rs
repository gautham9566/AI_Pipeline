//! TinyASR ensemble V3, independent Windows executable and offline CLI.
mod audio;
mod cache;
mod engine;
mod merge;
mod native;
mod router;

use clap::Parser;
use engine::{Config, Engine, Stream, Transcript};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "TinyASR V3 Low RAM",
    version,
    about = "Parallel offline transcription. Open files or run without arguments for a file picker."
)]
struct Args {
    /// Local recordings.
    files: Vec<PathBuf>,
    /// Show the 75 catalog entries.
    #[arg(long)]
    list: bool,
    /// Restrict the decoder shortlist, for example hi,en,te.
    #[arg(long, value_delimiter = ',', conflicts_with = "exhaustive")]
    languages: Option<Vec<String>>,
    /// Try all 38 stock packs, with an extra English session for en-fa.
    #[arg(long)]
    exhaustive: bool,
    /// Soft language preferences in ambiguous passages, e.g. --prefer es,pt.
    #[arg(long,value_delimiter=',',conflicts_with_all=["v2","exhaustive"])]
    prefer: Vec<String>,
    /// Run the original V2 shortlist and fusion rules for comparison.
    #[arg(long, conflicts_with = "full")]
    v2: bool,
    /// Always decode the whole shortlist before V3 arbitration.
    #[arg(long)]
    full: bool,
    /// Maximum candidates per speech block. Ambiguous speech can use them all.
    #[arg(long, default_value_t = 3)]
    top_k: usize,
    /// Maximum parallel tasks for window analysis and recognizers.
    #[arg(long, default_value_t = 3)]
    workers: usize,
    /// Maximum resident ASR packs. Smaller values use more reloads, never fewer languages.
    #[arg(long, default_value_t = 3)]
    cache_packs: usize,
    /// Enable the selected M4A-2 Hindi-English model.
    #[arg(long)]
    use_m4a: bool,
    /// Process rolling four-second blocks with one second of context.
    #[arg(long)]
    streaming: bool,
    /// Use native live sessions within buffered windows.
    #[arg(long)]
    native_live: bool,
    /// Stream 16 kHz mono signed PCM16 little-endian from standard input. Emit JSON Lines.
    #[arg(long,conflicts_with_all=["files","batch","jsonl"])]
    stdin: bool,
    /// Read a UTF-8 list of files, one per line.
    #[arg(long, conflicts_with = "files")]
    batch: Option<PathBuf>,
    /// Write one JSON object per input file instead of a pair of TXT and JSON files.
    #[arg(long, conflicts_with = "out")]
    jsonl: Option<PathBuf>,
    /// Output directory, defaults to transcripts beside this executable.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Directory containing the local model weights.
    #[arg(long)]
    assets: Option<PathBuf>,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn home() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let root = exe.parent().ok_or("Cannot locate program directory")?;
    for dir in root.ancestors().take(4) {
        if dir.join("assets").is_dir() && (dir == root || dir.join("catalog.json").is_file()) {
            return Ok(dir.to_path_buf());
        }
    }
    Ok(root.to_path_buf())
}

fn save(out: &Path, path: &Path, r: &Transcript) -> Result<PathBuf> {
    fs::create_dir_all(out)?;
    let stem: String = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .chars()
        .take(75)
        .collect();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_micros();
    let base = format!("{stem}-v3-lowram-{}-{stamp}", r.mode);
    let txt = out.join(format!("{base}.txt"));
    let mut file = BufWriter::new(File::create_new(out.join(format!("{base}.json")))?);
    serde_json::to_writer_pretty(&mut file, r)?;
    file.flush()?;
    writeln!(File::create_new(&txt)?, "{}", r.text)?;
    Ok(txt)
}

fn pcm_stream(engine: &Engine) -> Result<()> {
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = io::stdout().lock();
    let mut session = Stream::new(engine);
    let mut emit = |part: engine::Block| -> Result<()> {
        let response = serde_json::json!({
            "text":merge::format_words(&part.words),
            "words":part.words,
            "start":part.trace.keep_start_s,"end":part.trace.keep_end_s,
            "recognizers":part.trace.selected,
            "route":part.trace.route, "policy":part.trace.policy, "uncertain":part.trace.uncertain,
        });
        writeln!(output, "{response}")?;
        output.flush()?;
        Ok(())
    };
    let mut buffer = [0u8; 6400];
    let mut carry = 0;
    loop {
        let n = input.read(&mut buffer[carry..])?;
        if n == 0 {
            break;
        }
        let n = n + carry;
        let pcm: Vec<_> = buffer[..n]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.)
            .collect();
        let mut ready = Vec::new();
        session.push(&pcm, |b| ready.push(b))?;
        for b in ready {
            emit(b)?;
        }
        carry = n % 2;
        if carry == 1 {
            buffer[0] = buffer[n - 1];
        }
    }
    if carry != 0 {
        return Err("Truncated PCM16 sample".into());
    }
    let mut tail = None;
    session.finish(|b| tail = Some(b))?;
    if let Some(b) = tail {
        emit(b)?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let args = Args::parse();
    if args.list {
        for (code, info) in engine::catalog() {
            println!(
                "{code:14} {:25} {} ({})",
                info.name, info.pack, info.profile
            );
        }
        return Ok(());
    }
    if args.native_live && !(args.streaming || args.stdin) {
        return Err("--native-live requires --streaming or --stdin".into());
    }
    let root = home()?;
    let assets = args.assets.unwrap_or_else(|| root.join("assets"));
    let out = args.out.unwrap_or_else(|| root.join("transcripts"));
    let files = if let Some(path) = &args.batch {
        let lines = fs::read_to_string(path)?;
        let files: Vec<_> = lines
            .trim_start_matches('\u{feff}')
            .lines()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .collect();
        if files.is_empty() {
            return Err("The batch list is empty".into());
        }
        files
    } else if args.files.is_empty() && !args.stdin {
        audio::choose()?
    } else {
        args.files
    };
    if files.is_empty() && !args.stdin {
        return Ok(());
    }
    let start = Instant::now();
    let cfg = Config {
        languages: args.languages,
        workers: args.workers,
        cache_packs: args.cache_packs,
        top_k: args.top_k,
        use_m4a: args.use_m4a,
        native_live: args.native_live,
        exhaustive: args.exhaustive,
        prefer: args.prefer,
        v2: args.v2 || args.exhaustive,
        full: args.full,
    };
    let engine = Engine::new(&assets, cfg)?;
    if args.stdin {
        return pcm_stream(&engine);
    }
    let mut jsonl = if let Some(path) = args.jsonl {
        Some(BufWriter::new(File::create_new(path)?))
    } else {
        None
    };
    eprintln!(
        "TinyASR V3 Low RAM  |  up to {} candidates  |  {} workers  |  {} cache slots  |  {} files",
        engine.config.top_k,
        args.workers,
        args.cache_packs,
        files.len()
    );
    let mut failed = 0;
    let mut total_audio = 0.;
    let mut total_compute = 0.;
    for (i, path) in files.iter().enumerate() {
        if jsonl.is_none() || i % 10 == 0 {
            eprintln!(
                "[{}/{}] {}",
                i + 1,
                files.len(),
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
        let record = engine.transcribe_file(path, args.streaming);
        let r = match record {
            Ok(r) => r,
            Err(e) if jsonl.is_none() => {
                eprintln!("{}: {e}", path.display());
                failed += 1;
                continue;
            }
            Err(e) => return Err(format!("{}: {e}", path.display()).into()),
        };
        total_audio += r.timing.audio_seconds;
        total_compute += r.timing.seconds;
        if let Some(writer) = jsonl.as_mut() {
            serde_json::to_writer(&mut *writer, &r)?;
            writeln!(writer)?;
            writer.flush()?;
        } else {
            let txt = save(&out, path, &r)?;
            println!(
                "{}\nSaved {}",
                if r.text.is_empty() {
                    "[No speech transcribed]"
                } else {
                    &r.text
                },
                txt.display()
            );
        }
    }
    eprintln!(
        "Audio {:.2}s  |  recognition {:.2}s  |  elapsed {:.2}s",
        total_audio,
        total_compute,
        start.elapsed().as_secs_f64()
    );
    let stats = engine.cache_stats();
    eprintln!(
        "Pack cache  |  peak {}/{}  |  {} hits  |  {} misses  |  {} evictions",
        stats.peak, engine.config.cache_packs, stats.hits, stats.misses, stats.evictions
    );
    if failed > 0 {
        return Err(format!("{failed} file(s) failed").into());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("TinyASR V3 error: {e}");
        std::process::exit(1);
    }
}
