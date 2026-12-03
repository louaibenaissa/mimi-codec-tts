"""Mimi audio tokenizer: waveform <-> (frames, 8) codes."""

from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import MimiModel

MIMI_SR = 24_000
FRAME_RATE = 12.5
N_CODEBOOKS = 8


def load_mimi(device: str = "cpu") -> MimiModel:
    return MimiModel.from_pretrained("kyutai/mimi").to(device).eval()


def load_wav(path: Path) -> torch.Tensor:
    """Load a wav as a mono (1, 1, samples) float tensor at 24 kHz."""
    audio, sr = sf.read(path, dtype="float32")
    wav = torch.from_numpy(audio)
    if wav.ndim == 2:  # (samples, channels) -> mono
        wav = wav.mean(dim=1)
    if sr != MIMI_SR:  # LJSpeech is 22.05 kHz
        wav = AF.resample(wav, orig_freq=sr, new_freq=MIMI_SR)
    return wav.view(1, 1, -1)


@torch.no_grad()
def encode(model: MimiModel, wav: torch.Tensor) -> torch.Tensor:
    """(1, 1, samples) waveform -> (frames, 8) int16 codes."""
    out = model.encode(wav.to(model.device), num_quantizers=N_CODEBOOKS)
    codes = out.audio_codes[0]  # (8, frames)
    return codes.T.contiguous().to(torch.int16).cpu()  # (frames, 8)


@torch.no_grad()
def decode(model: MimiModel, codes: torch.Tensor) -> torch.Tensor:
    """(frames, 8) codes -> (samples,) waveform."""
    audio_codes = codes.T.unsqueeze(0).long().to(model.device)  # (1, 8, frames)
    return model.decode(audio_codes).audio_values[0, 0].cpu()