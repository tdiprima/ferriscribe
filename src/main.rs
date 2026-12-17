use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::{exit, Command, Stdio},
    thread,
};

use indicatif::{ProgressBar, ProgressStyle};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MODEL_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const DEFAULT_MODEL: &str = "medium-q8_0";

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
    let samples = decode_audio(audio_path)?;
    let model = model_path(&env::var("WHISPER_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into()))?;
    let text = transcribe(&model, &samples)?;

    let out_path = audio_path.with_extension("txt");
    fs::write(&out_path, text)?;
    println!("✨ Transcript saved to: {}", out_path.display());
    Ok(())
}

/// Decodes any format ffmpeg knows to the 16 kHz mono f32 samples Whisper needs.
fn decode_audio(path: &Path) -> Result<Vec<f32>> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        // Absolute path: ffmpeg cannot misread it as an option or a protocol
        .arg(path.canonicalize()?)
        .args(["-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("could not run ffmpeg (is it installed?): {e}"))?;
    if !out.status.success() {
        return Err("ffmpeg could not decode the audio".into());
    }
    let samples = samples_from_bytes(&out.stdout);
    if samples.is_empty() {
        return Err("no audio found in the file".into());
    }
    Ok(samples)
}

fn samples_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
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
    eprintln!("Downloading model {name} (first run only)...");
    // Download to a temporary name so an interrupted download is never used as a model
    let part = dir.join(format!("{file}.part"));
    let status = Command::new("curl")
        .args(["-fL", "--proto", "=https", "--progress-bar", "-o"])
        .arg(&part)
        .arg(format!("{MODEL_URL}/{file}"))
        .status()?;
    if !status.success() {
        return Err(format!("could not download model {name}").into());
    }
    fs::rename(&part, &path)?;
    Ok(path)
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
        assert_eq!(samples_from_bytes(&bytes), [0.5, -1.0]);
    }
}
