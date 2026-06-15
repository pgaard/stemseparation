import gradio as gr
import os
import subprocess
import shutil
import tempfile
import time
from pathlib import Path


MODELS = [
    "htdemucs",       # Default, best quality hybrid transformer
    "htdemucs_ft",    # Fine-tuned, slower but better quality
    "htdemucs_6s",    # 6 stems (vocals, drums, bass, guitar, piano, other)
    "mdx_extra",      # MDX-Net based
]

STEM_MODES = {
    "All stems": None,
    "Vocals + Accompaniment (2 stems)": "vocals",
    "Drums + Rest (2 stems)": "drums",
    "Bass + Rest (2 stems)": "bass",
}

# Quality presets: (model override, shifts, overlap)
QUALITY_PRESETS = {
    "Fast": (None, 1, 0.25),
    "Better (4x slower)": ("htdemucs_ft", 1, 0.25),
    "Best (20x slower)": ("htdemucs_ft", 5, 0.5),
}


def _detect_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def separate(audio_path: str, model: str, quality: str, stem_mode: str, mp3_output: bool, mp3_bitrate: int):
    if not audio_path:
        raise gr.Error("Please upload an audio file.")

    audio = Path(audio_path)
    outdir = Path(tempfile.mkdtemp(prefix="demucs_"))

    model_override, shifts, overlap = QUALITY_PRESETS[quality]
    active_model = model_override or model

    wrapper = str(Path(__file__).parent / "run_demucs.py")
    cmd = [
        shutil.which("uv") or "uv", "run", "python", wrapper,
        "--out", str(outdir),
        "-n", active_model,
        "-d", _detect_device(),
        "--shifts", str(shifts),
        "--overlap", str(overlap),
    ]

    two_stems = STEM_MODES[stem_mode]
    if two_stems:
        cmd += ["--two-stems", two_stems]

    if mp3_output:
        cmd += ["--mp3", f"--mp3-bitrate={mp3_bitrate}"]

    cmd.append(str(audio))

    yield "Separating stems... this may take a while.", *([None] * 6)

    start_time = time.time()
    env = {**os.environ, "TORCHAUDIO_BACKEND": "ffmpeg"}
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(f"Return code: {result.returncode}")
    if result.stdout:
        print(f"STDOUT:\n{result.stdout}")
    if result.stderr:
        print(f"STDERR:\n{result.stderr}")

    if result.returncode != 0:
        err = (result.stderr + result.stdout).strip()
        raise gr.Error(f"Demucs failed:\n{err[-2000:]}")

    # Collect output stems
    stem_dir = outdir / active_model / audio.stem
    if not stem_dir.exists():
        raise gr.Error(f"Output directory not found: {stem_dir}")

    # Map output files by stem name to the correct UI slot
    # Rename to "{songname}_{stem}.{ext}" so downloads are labeled
    UI_SLOTS = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    stem_files = {}
    song_name = audio.stem
    for f in list(stem_dir.iterdir()):
        if f.suffix in (".wav", ".mp3"):
            new_name = f"{song_name}_{f.stem}{f.suffix}"
            new_path = f.with_name(new_name)
            f.rename(new_path)
            stem_files[new_path.stem.replace(f"{song_name}_", "").lower()] = str(new_path)

    # Also handle 2-stem mode outputs like "no_vocals", "no_drums", etc.
    for key, path in list(stem_files.items()):
        if key.startswith("no_"):
            stem_files.setdefault("other", path)

    elapsed = time.time() - start_time
    mins, secs = divmod(int(elapsed), 60)
    time_str = f"{mins}m {secs}s" if mins else f"{secs}s"
    status = f"Done in {time_str}! Separated into {len(stem_files)} stems: {', '.join(stem_files.keys())}"

    outputs = [stem_files.get(name) for name in UI_SLOTS]
    yield status, *outputs


def generate_click_track(audio_path: str, click_volume: float):
    if not audio_path:
        raise gr.Error("Please upload an audio file.")

    import librosa
    import numpy as np
    import soundfile as sf

    y, sr = librosa.load(audio_path, sr=None, mono=False)
    # Use mono for beat detection
    y_mono = librosa.to_mono(y) if y.ndim > 1 else y

    tempo, beats = librosa.beat.beat_track(y=y_mono, sr=sr, units="time")
    if hasattr(tempo, "__len__"):
        tempo = float(tempo[0])

    # Generate click sounds at beat positions
    click_track = np.zeros(len(y_mono), dtype=np.float32)

    click_len = int(0.01 * sr)
    t = np.arange(click_len) / sr
    click_sound = 0.8 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    click_sound *= np.linspace(1, 0, click_len).astype(np.float32)

    click_down = 0.9 * np.sin(2 * np.pi * 1500 * t).astype(np.float32)
    click_down *= np.linspace(1, 0, click_len).astype(np.float32)

    beats_per_bar = 4

    for i, beat_time in enumerate(beats):
        sample_idx = int(beat_time * sr)
        if sample_idx + click_len > len(click_track):
            break
        if i % beats_per_bar == 0:
            click_track[sample_idx:sample_idx + click_len] += click_down
        else:
            click_track[sample_idx:sample_idx + click_len] += click_sound

    # Save click-only track
    click_path = Path(tempfile.mktemp(suffix=".wav", prefix="click_"))
    sf.write(str(click_path), click_track, sr)

    # Mix click with original audio
    vol = click_volume / 100.0
    if y.ndim > 1:
        # Stereo: add click to both channels
        mixed = y.copy().astype(np.float32)
        for ch in range(mixed.shape[0]):
            mixed[ch] += click_track * vol
        mixed = mixed.T  # soundfile expects (samples, channels)
    else:
        mixed = y_mono + click_track * vol

    # Normalize to prevent clipping
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed /= peak

    mix_path = Path(tempfile.mktemp(suffix=".wav", prefix="click_mix_"))
    sf.write(str(mix_path), mixed, sr)

    info = f"Tempo: {tempo:.1f} BPM | {len(beats)} beats detected | Assumed 4/4 time"
    return info, str(click_path), str(mix_path)


def build_ui():
    with gr.Blocks(title="Stem Separator", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Stem Separator\nSplit any song into individual stems using AI (Demucs)")

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(label="Upload audio", type="filepath")
                model = gr.Dropdown(choices=MODELS, value="htdemucs", label="Model")
                quality = gr.Dropdown(
                    choices=list(QUALITY_PRESETS.keys()),
                    value="Fast",
                    label="Quality",
                    info="Better/Best override the model with htdemucs_ft",
                )
                stem_mode = gr.Dropdown(
                    choices=list(STEM_MODES.keys()),
                    value="All stems",
                    label="Separation mode",
                )
                with gr.Row():
                    mp3_output = gr.Checkbox(label="MP3 output", value=False)
                    mp3_bitrate = gr.Slider(128, 320, value=320, step=32, label="MP3 bitrate")
                btn = gr.Button("Separate", variant="primary", size="lg")

            with gr.Column(scale=2):
                status = gr.Textbox(label="Status", interactive=False)
                stem_outputs = []
                with gr.Row():
                    for name in ["Vocals", "Drums", "Bass"]:
                        stem_outputs.append(gr.Audio(label=name, type="filepath"))
                with gr.Row():
                    for name in ["Guitar", "Piano", "Other"]:
                        stem_outputs.append(gr.Audio(label=name, type="filepath"))

        btn.click(
            fn=separate,
            inputs=[audio_input, model, quality, stem_mode, mp3_output, mp3_bitrate],
            outputs=[status, *stem_outputs],
        )

        gr.Markdown("---")
        gr.Markdown("## Click Track Generator\nDetect tempo and generate a click track synced to your song")
        with gr.Row():
            with gr.Column(scale=1):
                click_input = gr.Audio(label="Upload audio", type="filepath")
                click_volume = gr.Slider(10, 200, value=80, step=10, label="Click volume %")
                click_btn = gr.Button("Generate Click Track", variant="primary")
            with gr.Column(scale=2):
                click_info = gr.Textbox(label="Tempo Info", interactive=False)
                click_output = gr.Audio(label="Click Only", type="filepath")
                click_mix = gr.Audio(label="Click + Original (preview)", type="filepath")

        click_btn.click(
            fn=generate_click_track,
            inputs=[click_input, click_volume],
            outputs=[click_info, click_output, click_mix],
        )

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch()
