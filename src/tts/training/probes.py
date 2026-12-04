"""Teacher-forced losses under different temporal-transformer inputs (targets are always the true codes).

  clean      : true codes, as in training (without the training-time corruption)
  gen        : codebooks 2-8 of the input replaced by the model's own samples (temperature 0.8, top-k 50, drawn
               from the clean pass's depth logits). This is what generation feeds back, so its codebook-1
               loss tracks generation quality better than the clean loss does.
  wrong_text : texts rotated within the batch. A large codebook-1 gap vs clean = the model reads the text.
  random_ac  : codebooks 2-8 of the input replaced by uniform random codes (robustness to garbage acoustics).

On a training subset vs the val set, clean vs gen also shows memorization: if the model memorized clips through
their exact acoustic codes, the train advantage vanishes under `gen`.
"""

import torch
from torch.utils.data import DataLoader

from tts.models.sampling import sample_logits
from tts.models.tts_model import TTSModel

PROBES = ("clean", "gen", "wrong_text", "random_ac")


def _loss(model, text, codes, mask, input_codes=None):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=text.is_cuda):
        logits, _, per_cb = model(text, codes, n_ref=0, frame_mask=mask, input_codes=input_codes)
    return logits, per_cb.float()


@torch.no_grad()
def probe_losses(model: TTSModel, loader: DataLoader, device: str, probes=("clean", "gen"),
                 seed: int = 0) -> dict[str, torch.Tensor]:
    """-> {probe: per-codebook loss (n_codebooks,)}, averaged over frames. Leaves the model in its prior mode."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)  # same samples every eval: comparable numbers
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, float] = {}

    def add(name: str, per_cb: torch.Tensor, w: float) -> None:
        sums[name] = sums.get(name, 0.0) + per_cb.cpu() * w
        counts[name] = counts.get(name, 0.0) + w

    for batch in loader:
        text, codes, mask = (batch[k].to(device, non_blocking=True) for k in ("text", "codes", "frame_mask"))
        real = codes != model.eos_code
        w = mask.sum().item()
        logits, per_cb = _loss(model, text, codes, mask)
        if "clean" in probes:
            add("clean", per_cb, w)
        if "gen" in probes:
            sampled = sample_logits(logits[..., :model.eos_code], 0.8, 50, gen)  # never EOS for a real frame
            inp = codes.clone()
            inp[..., 1:] = torch.where(real[..., 1:], sampled[..., 1:], codes[..., 1:])
            add("gen", _loss(model, text, codes, mask, inp)[1], w)
        if "wrong_text" in probes and text.shape[0] > 1:  # needs a second clip to borrow a transcript from
            add("wrong_text", _loss(model, torch.roll(text, 1, 0), codes, mask)[1], w)
        if "random_ac" in probes:
            inp = codes.clone()
            rnd = torch.randint(0, model.eos_code, codes[..., 1:].shape, device=device, generator=gen)
            inp[..., 1:] = torch.where(real[..., 1:], rnd, codes[..., 1:])
            add("random_ac", _loss(model, text, codes, mask, inp)[1], w)
    model.train(was_training)
    return {p: sums[p] / counts[p] for p in probes if p in sums}
