import pytest
import torch

from tts.models.config import ModelConfig
from tts.models.depth import DepthTransformer

B, T, D_TEMPORAL, N_CODEBOOKS, VOCAB = 2, 5, 96, 8, 2048


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        vocab_size=VOCAB,
        max_seq_len=N_CODEBOOKS,
        attn_type="mha",
        dropout=0.0,
    )
    return DepthTransformer(cfg, d_temporal=D_TEMPORAL, n_codebooks=N_CODEBOOKS).eval()


def random_inputs():
    h = torch.randn(B, T, D_TEMPORAL)
    codes = torch.randint(0, VOCAB, (B, T, N_CODEBOOKS))
    return h, codes


def test_output_shape(model):
    h, codes = random_inputs()
    with torch.no_grad():
        logits = model(h, codes)
    assert logits.shape == (B, T, N_CODEBOOKS, VOCAB)


def test_non_contiguous_h(model):
    """h comes from slicing the temporal output, so it is usually non-contiguous."""
    H = torch.randn(B, T + 3, D_TEMPORAL)
    h = H[:, 2:-1]
    assert not h.is_contiguous()
    codes = torch.randint(0, VOCAB, (B, T, N_CODEBOOKS))
    with torch.no_grad():
        logits = model(h, codes)
    assert logits.shape == (B, T, N_CODEBOOKS, VOCAB)


@pytest.mark.parametrize("k", range(N_CODEBOOKS))
def test_causality_within_frame(model, k):
    """Changing codebook k must not change the predictions for codebooks 0..k."""
    h, codes = random_inputs()
    codes_changed = codes.clone()
    codes_changed[..., k] = (codes[..., k] + 1) % VOCAB

    with torch.no_grad():
        before = model(h, codes)
        after = model(h, codes_changed)

    # Steps 0..k predict codebooks 0..k: none of them may see codebook k.
    assert torch.allclose(before[:, :, : k + 1], after[:, :, : k + 1], atol=1e-6)

    # Codebook k is the input of step k+1, so later steps should change.
    # The last codebook is never an input, so nothing changes for it.
    if k < N_CODEBOOKS - 1:
        assert not torch.allclose(before[:, :, k + 1 :], after[:, :, k + 1 :])


def test_frames_are_independent(model):
    """Changing frame 0's codes must not affect any other frame."""
    h, codes = random_inputs()
    codes_changed = codes.clone()
    codes_changed[:, 0] = (codes[:, 0] + 1) % VOCAB

    with torch.no_grad():
        before = model(h, codes)
        after = model(h, codes_changed)

    assert torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)
    assert not torch.allclose(before[:, 0], after[:, 0])