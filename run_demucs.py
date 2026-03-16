"""Wrapper to run demucs with soundfile backend, bypassing torchcodec."""
import sys
import soundfile as sf
import torch
import torchaudio


def _load_soundfile(filepath, **kwargs):
    data, samplerate = sf.read(str(filepath), dtype="float32", always_2d=True)
    # soundfile returns (samples, channels), torch expects (channels, samples)
    tensor = torch.from_numpy(data.T)
    return tensor, samplerate


# Patch torchaudio.load before demucs imports it
torchaudio.load = _load_soundfile

from demucs.separate import main

if __name__ == "__main__":
    main()
