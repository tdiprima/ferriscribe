use std::{
    env,
    error::Error,
    fs,
    io::{BufReader, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    process::{exit, Command, Stdio},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use indicatif::{ProgressBar, ProgressStyle};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MODEL_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const DEFAULT_MODEL: &str = "medium-q8_0";
const SAMPLE_RATE: usize = 16_000;
/// Keeps memory use sane, and the sample count far below the i32 limit in whisper.cpp.
const MAX_HOURS: usize = 12;

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [audio] = args.as_slice() else {
        eprintln!("Usage: ferriscribe <audio_file>");
        exit(2);
    };
    if audio == "-h" || audio == "--help" {
        println!("Usage: ferriscribe <audio_file>\n\nSaves the transcript next to the audio file as .txt.\nSet WHISPER_MODEL to change the model (default: {DEFAULT_MODEL}).");
        return;
    }
    if let Err(e) = run(Path::new(audio)) {
        eprintln!("Error: {e}");
        exit(1);
    }
}

fn run(audio_path: &Path) -> Result<()> {
    if !audio_path.is_file() {
        return Err(format!("Bruh... can't find: {}", audio_path.display()).into());
    }
    let out_path = audio_path.with_extension("txt");
    if same_file(audio_path, &out_path)? {
        return Err(format!(
            "transcript would overwrite the audio file: {}",
            out_path.display()
        )
        .into());
    }
    let samples = decode_audio(audio_path)?;
    let model = model_path(&env::var("WHISPER_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into()))?;
    let text = transcribe(&model, &samples)?;

    write_atomic(&out_path, &text)?;
    println!("✨ Transcript saved to: {}", out_path.display());
    Ok(())
}

/// True if `out` exists and resolves, through any symlinks, to the same file as `audio`.
fn same_file(audio: &Path, out: &Path) -> Result<bool> {
    let audio = audio.canonicalize()?;
    Ok(out.canonicalize().is_ok_and(|out| out == audio))
}

/// Replaces `path` only once the new content is fully on disk. A symlink at `path` is
/// replaced, not followed.
fn write_atomic(path: &Path, text: &str) -> Result<()> {
    let old_permissions = fs::metadata(path).ok().map(|m| m.permissions());
    if old_permissions.as_ref().is_some_and(|p| p.readonly()) {
        return Err(format!("transcript is read-only: {}", path.display()).into());
    }

    let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let tmp = path.with_file_name(format!(".ferriscribe-{}-{nanos}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&tmp)?;
    let written = (|| {
        // Keep a private transcript private
        if let Some(permissions) = old_permissions {
            file.set_permissions(permissions)?;
        }
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file); // Windows cannot rename an open file
        fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    Ok(written?)
}

/// Decodes any format ffmpeg knows to the 16 kHz mono f32 samples Whisper needs.
fn decode_audio(path: &Path) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        // -xerror: without it, ffmpeg skips damaged audio and still reports success
        .args(["-v", "error", "-nostdin", "-xerror", "-i"])
        // Absolute path: ffmpeg cannot misread it as an option or a protocol
        .arg(path.canonicalize()?)
        .args(["-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run ffmpeg (is it installed?): {e}"))?;
    let stdout = child.stdout.take().ok_or("no ffmpeg output")?;
    let samples = read_samples(BufReader::new(stdout), MAX_HOURS * 3600 * SAMPLE_RATE);
    if samples.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let samples = samples?;
    if !status.success() {
        return Err("ffmpeg could not decode the audio".into());
    }
    if samples.is_empty() {
        return Err("no audio found in the file".into());
    }
    Ok(samples)
}

/// Reads little-endian f32 samples until the end, or fails if there are more than `max`.
fn read_samples(mut input: impl Read, max: usize) -> Result<Vec<f32>> {
    let mut samples = Vec::new();
    let mut bytes = [0; 4];
    loop {
        match input.read_exact(&mut bytes) {
            Ok(()) if samples.len() == max => {
                return Err(
                    format!("audio is longer than {MAX_HOURS} hours; split it first").into(),
                )
            }
            Ok(()) => samples.push(f32::from_le_bytes(bytes)),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(samples),
            Err(e) => return Err(e.into()),
        }
    }
}

/// The name goes into a URL and a file path, so allow only plain model names.
fn valid_model_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
}

/// Returns the cached model file, downloading it on first use.
fn model_path(name: &str) -> Result<PathBuf> {
    if !valid_model_name(name) {
        return Err(format!("invalid model name: {name}").into());
    }
    let dir = env::home_dir()
        .ok_or("no home directory")?
        .join(".cache/ferriscribe");
    let file = format!("ggml-{name}.bin");
    let path = dir.join(&file);
    if path.is_file() {
        return Ok(path);
    }

    fs::create_dir_all(&dir)?;
    download_once(&path, |part| {
        eprintln!("Downloading model {name} (first run only)...");
        let status = Command::new("curl")
            .args(["-fL", "--proto", "=https", "--progress-bar", "-o"])
            .arg(part)
            .arg(format!("{MODEL_URL}/{file}"))
            .status()?;
        if !status.success() {
            return Err(format!("could not download model {name}").into());
        }
        Ok(())
    })?;
    Ok(path)
}

/// Runs `download` unless another process has already produced `path`. It writes to a
/// temporary name, so an interrupted download is never used as a model.
fn download_once(path: &Path, download: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    // Released on drop or process exit. Never deleted: a waiter could hold the old file
    // while a newcomer locks a new one.
    let lock = fs::File::create(path.with_added_extension("lock"))?;
    if lock.try_lock().is_err() {
        eprintln!("Waiting for another download of this model...");
        lock.lock()?;
    }
    if path.is_file() {
        return Ok(());
    }

    let part = path.with_added_extension("part");
    // Unlink any leftover: a curl orphaned by a killed run may still be writing to it
    let _ = fs::remove_file(&part);
    let result = download(&part).and_then(|()| Ok(fs::rename(&part, path)?));
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

fn transcribe(model: &Path, samples: &[f32]) -> Result<String> {
    // Silences whisper.cpp's own log output
    whisper_rs::install_logging_hooks();
    let ctx = WhisperContext::new_with_params(model, WhisperContextParameters::default())?;
    let mut state = ctx.create_state()?;

    let bar = ProgressBar::new(100).with_style(ProgressStyle::with_template(
        "✨ Transcribing... {bar:40} {percent:>3}% {elapsed_precise} {eta_precise}",
    )?);
    bar.enable_steady_tick(std::time::Duration::from_millis(500));

    let mut params = FullParams::new(SamplingStrategy::BeamSearch {
        beam_size: 5,
        patience: -1.0,
    });
    params.set_language(Some("auto"));
    params.set_n_threads(thread::available_parallelism()?.get().min(8) as i32);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    let progress = bar.clone();
    params.set_progress_callback_safe(move |p: i32| progress.set_position(p.clamp(0, 100) as u64));

    state.full(params, samples)?;
    bar.finish_and_clear();

    let mut text = String::new();
    for segment in state.as_iter() {
        text.push_str(&segment.to_str_lossy()?);
    }
    Ok(text.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names() {
        for ok in ["medium", "base.en", "large-v3-turbo-q5_0"] {
            assert!(valid_model_name(ok), "{ok}");
        }
        for bad in ["", "../x", "a/b", ".hidden", "a?b", "a b"] {
            assert!(!valid_model_name(bad), "{bad}");
        }
    }

    #[test]
    fn samples() {
        let mut bytes = 0.5f32.to_le_bytes().to_vec();
        bytes.extend((-1.0f32).to_le_bytes());
        bytes.push(0);
        assert_eq!(read_samples(&bytes[..], 2).unwrap(), [0.5, -1.0]);
        assert!(read_samples(&bytes[..], 1).is_err());
    }

    /// Needs ffmpeg, like the program itself.
    #[test]
    fn damaged_audio_is_an_error() {
        // One second of 16 kHz mono 16-bit silence
        let mut wav = b"RIFF\x24\x7d\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
        wav.extend(b"\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\0\x7d\0\0");
        wav.resize(44 + 32000, 0);

        let path = env::temp_dir().join(format!("ferriscribe-{}.wav", std::process::id()));
        fs::write(&path, &wav).unwrap();
        let whole = decode_audio(&path);
        fs::write(&path, &wav[..20001]).unwrap();
        let truncated = decode_audio(&path);
        fs::remove_file(&path).unwrap();

        assert_eq!(whole.unwrap().len(), 16000);
        assert!(truncated.is_err());
    }

    #[test]
    fn concurrent_downloads_run_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = env::temp_dir().join(format!("ferriscribe-dl-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("m.bin");
        let part = dir.join("m.bin.part");

        let failed = download_once(&path, |part| {
            fs::write(part, "partial")?;
            Err("network".into())
        });
        assert!(failed.is_err());
        assert!(!part.exists() && !path.exists());

        let downloads = AtomicUsize::new(0);
        thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    download_once(&path, |part| {
                        downloads.fetch_add(1, Ordering::SeqCst);
                        fs::write(part, "model")?;
                        thread::sleep(std::time::Duration::from_millis(100));
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
        assert_eq!(fs::read_to_string(&path).unwrap(), "model");
        assert!(!part.exists());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn output_never_destroys_audio() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = env::temp_dir().join(format!("ferriscribe-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let (wav, txt) = (dir.join("a.wav"), dir.join("a.txt"));
        fs::write(&wav, "audio").unwrap();

        assert!(!same_file(&wav, &txt).unwrap());
        assert!(same_file(&wav, &wav).unwrap());
        symlink(&wav, &txt).unwrap();
        assert!(same_file(&wav, &txt).unwrap());
        assert!(run(&wav).is_err());

        // Even without the check, a link is replaced and its target survives
        write_atomic(&txt, "one").unwrap();
        assert_eq!(fs::read_to_string(&wav).unwrap(), "audio");
        assert_eq!(fs::read_to_string(&txt).unwrap(), "one");

        fs::set_permissions(&txt, fs::Permissions::from_mode(0o600)).unwrap();
        write_atomic(&txt, "two").unwrap();
        assert_eq!(fs::read_to_string(&txt).unwrap(), "two");
        assert_eq!(
            fs::metadata(&txt).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // A failed replace leaves no temporary file behind
        let blocked = dir.join("dir.txt");
        fs::create_dir(&blocked).unwrap();
        assert!(write_atomic(&blocked, "x").is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);

        fs::remove_dir_all(&dir).unwrap();
    }
}
