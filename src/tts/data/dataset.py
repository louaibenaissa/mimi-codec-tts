"""Tokenized corpora as (text IDs, Mimi codes) pairs, plus batching.

Batch layout (n_ref = 0):
    text:  [PAD ... PAD  BOS t1 ... tn SEP]       left-padded, so SEP is the last column for everyone
    codes: [frame1 ... frameN  EOS  PAD-frames]   right-padded; one EOS frame marks "speech is over"
    frame_mask: True for real frames + the EOS frame, False for padding (excluded from the loss)
The model hides PAD positions from attention, so padding does not change what a row computes.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from tts.data.text_tokenizer import text_to_symbols

CODEBOOK_SIZE = 2048
EOS_CODE = CODEBOOK_SIZE  # one extra code index meaning "speech is over"
CODE_VOCAB_SIZE = CODEBOOK_SIZE + 1  # use this as the depth config's vocab_size (2049)


@dataclass
class Corpus:
    ids: list[str]
    texts: list[str]
    codes: list[torch.Tensor]  # each (frames, n_codebooks) int16
    speakers: list[str]
    symbols: list[list[str]]  # text after the front-end (characters or phonemes)


def _symbols_for_file(path: Path, texts: list[str], frontend: str) -> list[list[str]]:
    """Characters are computed on the fly; phonemes are slow, so they are cached next to the corpus file."""
    if frontend == "char":
        return [text_to_symbols(t, "char") for t in texts]
    cache = path.with_name(path.stem + f".{frontend}.json")
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if len(cached) == len(texts):
            return cached
    symbols = [text_to_symbols(t, frontend) for t in tqdm(texts, desc=f"{frontend}s for {path.name}")]
    cache.write_text(json.dumps(symbols, ensure_ascii=False), encoding="utf-8")
    return symbols


def load_corpus(paths: list[Path], frontend: str = "char") -> Corpus:
    """Load and concatenate tokenized corpora written by scripts/prepare_data.py.

    Two on-disk formats: "codes" as a list of (frames, 8) tensors (older LJSpeech files), or "codes_flat"
    (all frames, 8) + "lengths" (one tensor for the whole corpus: much faster to save and load)."""
    out = Corpus([], [], [], [], [])
    for path in map(Path, paths):
        d = torch.load(path)
        if "codes_flat" in d:
            codes = list(torch.split(d["codes_flat"], d["lengths"].tolist()))
        else:
            codes = d["codes"]
        out.ids += d["ids"]
        out.texts += d["texts"]
        out.codes += codes
        out.speakers += d.get("speakers") or [path.stem] * len(d["ids"])
        out.symbols += _symbols_for_file(path, d["texts"], frontend)
    return out


def split_indices(n: int, val_size: int, mode: str = "random", seed: int = 0) -> tuple[list[int], list[int]]:
    """-> (train indices, val indices). "random": a seeded random subset; "tail": the last val_size items
    (the original LJSpeech split: all from chapter LJ050, kept for comparisons with older runs)."""
    if mode == "tail":
        return list(range(n - val_size)), list(range(n - val_size, n))
    if mode != "random":
        raise ValueError(f"Unknown split mode {mode!r}")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    val = sorted(perm[:val_size])
    val_set = set(val)
    return [i for i in range(n) if i not in val_set], val


class TTSDataset(Dataset):
    def __init__(self, text_ids: list[list[int]], codes: list[torch.Tensor]):
        assert len(text_ids) == len(codes)
        self.text_ids = text_ids
        self.codes = codes

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.text_ids[i], dtype=torch.long), self.codes[i].long()

    def lengths(self) -> list[int]:
        """Temporal sequence length of each item (text + frames), for length bucketing."""
        return [len(t) + c.shape[0] for t, c in zip(self.text_ids, self.codes)]


def collate(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    B = len(batch)
    L = max(len(text) for text, _ in batch)
    T = max(codes.shape[0] for _, codes in batch) + 1  # +1 for the EOS frame
    n_codebooks = batch[0][1].shape[1]

    text = torch.full((B, L), pad_id, dtype=torch.long)
    codes = torch.full((B, T, n_codebooks), EOS_CODE, dtype=torch.long)  # padding value is irrelevant (masked)
    frame_mask = torch.zeros((B, T), dtype=torch.bool)

    for b, (t, c) in enumerate(batch):
        n = c.shape[0]
        text[b, L - len(t):] = t  # left-pad
        codes[b, :n] = c  # real frames; codes[b, n] stays EOS
        frame_mask[b, : n + 1] = True  # real frames + the EOS frame

    return {"text": text, "codes": codes, "frame_mask": frame_mask}


class BucketBatchSampler(Sampler[list[int]]):
    """Random batches of similar length: shuffle, sort each window of batch_size * window items by length,
    cut it into batches, then shuffle the batches. Far less padding, still a different mix every epoch."""

    def __init__(self, lengths: list[int], batch_size: int, window: int = 50, drop_last: bool = True, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.window = window
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        perm = torch.randperm(len(self.lengths), generator=g).tolist()
        span = self.batch_size * self.window
        batches = []
        for start in range(0, len(perm), span):
            chunk = sorted(perm[start:start + span], key=lambda i: self.lengths[i])
            for b in range(0, len(chunk), self.batch_size):
                batch = chunk[b:b + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        for i in torch.randperm(len(batches), generator=g).tolist():
            yield batches[i]

    def __len__(self) -> int:
        span = self.batch_size * self.window
        full, rem = divmod(len(self.lengths), span)
        last = rem // self.batch_size if self.drop_last else math.ceil(rem / self.batch_size)
        return full * self.window + last
