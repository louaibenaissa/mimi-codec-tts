import math

import pytest
import torch

import tts.models.attention as A
from tts.models.config import ModelConfig, build_attention

B, N, D = 2, 7, 32


def manual_attend(q, k, v, attn_mask, is_causal, dropout_p):
    """Reference: explicit scores + softmax (what the code did before switching to SDPA)."""
    n = q.shape[-2]
    allowed = attn_mask if attn_mask is not None else torch.ones(n, n, dtype=torch.bool).tril()
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    return torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1) @ v


def random_mask():
    m = torch.rand(B, 1, N, N) < 0.5
    return m | torch.eye(N, dtype=torch.bool)  # every row needs one visible key


@pytest.mark.parametrize("attn_type", ["mha", "gqa", "mla"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_sdpa_matches_manual(attn_type, use_mask, monkeypatch):
    torch.manual_seed(0)
    attn = build_attention(ModelConfig(d_model=D, n_heads=4, n_kv_heads=2, attn_type=attn_type,
                                       max_seq_len=N)).eval()
    x = torch.randn(B, N, D)
    mask = random_mask() if use_mask else None
    with torch.no_grad():
        fast = attn(x, attn_mask=mask)
        monkeypatch.setattr(A, "attend", manual_attend)
        ref = attn(x, attn_mask=mask)
    assert torch.allclose(fast, ref, atol=1e-5)


def test_causal_attention_ignores_the_future():
    torch.manual_seed(0)
    attn = build_attention(ModelConfig(d_model=D, n_heads=4, max_seq_len=N)).eval()
    x = torch.randn(1, N, D)
    x2 = x.clone()
    x2[:, -1] += 1.0
    with torch.no_grad():
        assert torch.allclose(attn(x)[:, :-1], attn(x2)[:, :-1], atol=1e-6)
