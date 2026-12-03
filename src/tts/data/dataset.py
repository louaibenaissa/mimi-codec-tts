"""LJSpeech as (text IDs, Mimi codes) pairs, plus the collate function that builds batches.

Batch layout (n_ref = 0 for LJSpeech):
    text:  [PAD ... PAD  t1 t2 ... tn SEP]        left-padded, so SEP is the last column for everyone
    codes: [frame1 ... frameN  EOS  PAD-frames]   right-padded; one EOS frame marks "speech is over"
    frame_mask: True for real frames + the EOS frame, False for padding (excluded from the loss)
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from tts.data.text_tokenizer import CharTokenizer

CODEBOOK_SIZE = 2048
EOS_CODE = CODEBOOK_SIZE  # one extra code index meaning "speech is over"
CODE_VOCAB_SIZE = CODEBOOK_SIZE + 1  # use this as the depth config's vocab_size (2049)


def load_tokenizer(data_path: Path, vocab_path: Path) -> CharTokenizer:
    """Load the saved vocabulary, or build it from the dataset texts the first time."""
    vocab_path = Path(vocab_path)
    if vocab_path.exists():
        return CharTokenizer.load(vocab_path)
    tokenizer = CharTokenizer.from_texts(torch.load(data_path)["texts"])
    tokenizer.save(vocab_path)
    return tokenizer


class TTSDataset(Dataset):
    def __init__(self, data_path: Path, tokenizer: CharTokenizer, split: str = "train", n_val: int = 100):
        data = torch.load(data_path)
        texts, codes = data["texts"], data["codes"]
        # Last n_val clips are held out for validation.
        if split == "train":
            sl = slice(0, len(texts) - n_val)
        elif split == "val":
            sl = slice(len(texts) - n_val, None)
        else:
            raise ValueError(f"Unknown split {split!r}")
        self.texts = texts[sl]
        self.codes = codes[sl]
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        text_ids = torch.tensor(self.tokenizer.encode(self.texts[i], add_sep=True), dtype=torch.long)
        codes = self.codes[i].long()  # (frames, 8); stored as int16 on disk
        return text_ids, codes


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