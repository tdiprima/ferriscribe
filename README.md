# Ferriscribe 🦀 

Ferris (the Rust crab) + scribe. A local audio transcription CLI with a progress bar, powered by
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) through
[whisper-rs](https://crates.io/crates/whisper-rs). Rust sibling of [SoundScribe](https://github.com/tdiprima/soundscribe).

Your audio never leaves your machine. Only the model is downloaded, once.

## Requirements

- To build: Rust, CMake and a C++ compiler with libclang (on macOS, the Xcode Command Line Tools)
- To run: `ffmpeg` and `curl` on your `PATH`

## Install

```bash
cargo install --path . --locked
```

## Usage

```bash
ferriscribe my_recording.m4a
```

This saves the transcript as `my_recording.txt` next to the audio file, replacing any existing file
with that name.

The first run downloads the model (about 820 MB) to `~/.cache/ferriscribe/`.

Set `WHISPER_MODEL` to use another model. Use the name of any
[ggml model](https://huggingface.co/ggerganov/whisper.cpp/tree/main) without `ggml-` and `.bin`:

```bash
WHISPER_MODEL=base ferriscribe my_recording.m4a
```

## License

[MIT](LICENSE)

<br>
