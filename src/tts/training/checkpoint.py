import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tts.data.text_tokenizer import TextTokenizer
from tts.models.config import ModelConfig, TTSConfig
from tts.models.tts_model import TTSModel


def save_checkpoint(path: Path, model: TTSModel, tokenizer: TextTokenizer, step: int, optimizer=None,
                    scheduler=None, **extra) -> None:
    """Everything needed to rebuild the model (configs + tokenizer), resume training, and reproduce the split.
    Written to a temporary file first, so an interrupted save never leaves a broken checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "t_cfg": asdict(model.t_cfg),
            "d_cfg": asdict(model.d_cfg),
            "tts_cfg": asdict(model.tts_cfg),
            "tokenizer": tokenizer.to_dict(),
            "step": step,
            **extra,  # e.g. metrics, val_ids, args, best_score
        },
        tmp,
    )
    for attempt in range(30):  # on Windows, replacing fails while another process is reading the file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(1)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[TTSModel, TextTokenizer, dict]:
    """-> (model in eval mode on `device`, tokenizer, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # our own files: they hold plain dicts too
    if "tts_cfg" not in ckpt or "tokenizer" not in ckpt:
        raise ValueError(f"{path} was saved by an older version of this code (no BOS token, no attention mask). "
                         "Use commit feae0d8 to load it.")
    model = TTSModel(ModelConfig(**ckpt["t_cfg"]), ModelConfig(**ckpt["d_cfg"]), TTSConfig(**ckpt["tts_cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), TextTokenizer.from_dict(ckpt["tokenizer"]), ckpt
