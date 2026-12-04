"""Text tokenizer: text -> symbols (characters or phonemes) -> IDs.

Encoded sequence: [BOS, s1, ..., sn, SEP]. BOS is always the first real token, so every sequence has the
same attention sink whether or not it is padded. The vocabulary is stored in checkpoints (to_dict/from_dict),
so generation always uses the vocabulary the model was trained with.

Front-ends:
  "char":    lowercased characters (no dependency)
  "phoneme": ARPAbet phonemes from g2p_en (optional dependency: `uv add g2p_en`; needs the NLTK data
             "averaged_perceptron_tagger_eng" and "cmudict", which g2p_en/nltk download on first use)
"""

import json
from pathlib import Path

PAD = "<pad>"
SEP = "<sep>"
BOS = "<bos>"
SPECIALS = [PAD, SEP, BOS]  # fixed IDs: PAD = 0, SEP = 1, BOS = 2; symbols start at 3
FRONTENDS = ("char", "phoneme")

_g2p = None


def _phonemes(text: str) -> list[str]:
    global _g2p
    if _g2p is None:
        try:
            from g2p_en import G2p
        except ImportError as e:
            raise ImportError("The phoneme front-end needs g2p_en: run `uv add g2p_en`.") from e
        _g2p = G2p()
    return [p for p in _g2p(text)]


def text_to_symbols(text: str, frontend: str) -> list[str]:
    if frontend == "char":
        return list(text.lower())
    if frontend == "phoneme":
        return _phonemes(text)
    raise ValueError(f"Unknown text front-end {frontend!r}; expected one of {FRONTENDS}")


class TextTokenizer:
    def __init__(self, symbols: list[str], frontend: str = "char"):
        assert frontend in FRONTENDS, f"Unknown text front-end {frontend!r}"
        self.frontend = frontend
        self.itos = SPECIALS + sorted(set(symbols) - set(SPECIALS))  # id -> symbol
        self.stoi = {s: i for i, s in enumerate(self.itos)}  # symbol -> id

    # --- building / saving
    @classmethod
    def from_symbol_lists(cls, symbol_lists: list[list[str]], frontend: str) -> "TextTokenizer":
        """Vocabulary = every symbol that appears in the (training) data."""
        return cls(sorted({s for syms in symbol_lists for s in syms}), frontend)

    def to_dict(self) -> dict:
        return {"frontend": self.frontend, "symbols": self.itos[len(SPECIALS):]}

    @classmethod
    def from_dict(cls, d: dict) -> "TextTokenizer":
        return cls(d["symbols"], d["frontend"])

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TextTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- ids
    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def sep_id(self) -> int:
        return self.stoi[SEP]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def to_symbols(self, text: str) -> list[str]:
        return text_to_symbols(text, self.frontend)

    def encode_symbols(self, symbols: list[str]) -> list[int]:
        """Symbols -> [BOS, ids..., SEP]. Symbols not in the vocabulary are dropped."""
        return [self.bos_id] + [self.stoi[s] for s in symbols if s in self.stoi] + [self.sep_id]

    def encode(self, text: str) -> list[int]:
        return self.encode_symbols(self.to_symbols(text))

    def decode(self, ids: list[int]) -> str:
        """IDs -> text, skipping special tokens (phonemes are joined with spaces)."""
        syms = [self.itos[i] for i in ids if i >= len(SPECIALS)]
        return "".join(syms) if self.frontend == "char" else " ".join(syms)
