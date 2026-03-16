import gradio as gr
import os
import subprocess
import shutil
import tempfile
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


def separate(audio_path: str, model: str, stem_mode: str, mp3_output: bool, mp3_bitrate: int):
    if not audio_path:
        raise gr.Error("Please upload an audio file.")

    audio = Path(audio_path)
    outdir = Path(tempfile.mkdtemp(prefix="demucs_"))

    wrapper = str(Path(__file__).parent / "run_demucs.py")
    cmd = [
        shutil.which("uv") or "uv", "run", "python", wrapper,
        "--out", str(outdir),
        "-n", model,
    ]

    two_stems = STEM_MODES[stem_mode]
    if two_stems:
        cmd += ["--two-stems", two_stems]

    if mp3_output:
        cmd += ["--mp3", f"--mp3-bitrate={mp3_bitrate}"]

    cmd.append(str(audio))

    yield "Separating stems... this may take a while.", *([None] * 6)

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
    stem_dir = outdir / model / audio.stem
    if not stem_dir.exists():
        raise gr.Error(f"Output directory not found: {stem_dir}")

    # Map output files by stem name to the correct UI slot
    UI_SLOTS = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    stem_files = {}
    for f in stem_dir.iterdir():
        if f.suffix in (".wav", ".mp3"):
            stem_files[f.stem.lower()] = str(f)

    # Also handle 2-stem mode outputs like "no_vocals", "no_drums", etc.
    for key, path in list(stem_files.items()):
        if key.startswith("no_"):
            stem_files.setdefault("other", path)

    status = f"Done! Separated into {len(stem_files)} stems: {', '.join(stem_files.keys())}"

    outputs = [stem_files.get(name) for name in UI_SLOTS]
    yield status, *outputs


def build_ui():
    with gr.Blocks(title="Stem Separator", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Stem Separator\nSplit any song into individual stems using AI (Demucs)")

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(label="Upload audio", type="filepath")
                model = gr.Dropdown(choices=MODELS, value="htdemucs", label="Model")
                stem_mode = gr.Dropdown(
                    choices=list(STEM_MODES.keys()),
                    value="All stems",
                    label="Separation mode",
                )
                with gr.Row():
                    mp3_output = gr.Checkbox(label="MP3 output", value=True)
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
            inputs=[audio_input, model, stem_mode, mp3_output, mp3_bitrate],
            outputs=[status, *stem_outputs],
        )

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch()
