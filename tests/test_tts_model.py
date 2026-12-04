import pytest
import torch

from tts.data.dataset import CODE_VOCAB_SIZE, EOS_CODE, collate
from tts.models.config import ModelConfig, TTSConfig
from tts.models.tts_model import TTSModel

TEXT_VOCAB, K = 20, 8  # text ids: 0 PAD, 1 SEP, 2 BOS, 3.. symbols


def make_model(prefix_lm=True, **tts_kwargs) -> TTSModel:
    torch.manual_seed(0)
    t_cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, vocab_size=TEXT_VOCAB, max_seq_len=96)
    d_cfg = ModelConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=CODE_VOCAB_SIZE, max_seq_len=K)
    return TTSModel(t_cfg, d_cfg, TTSConfig(prefix_lm=prefix_lm, **tts_kwargs)).eval()


def make_items(text_lens=(5, 9, 3), frame_lens=(6, 4, 8), seed=0):
    g = torch.Generator().manual_seed(seed)
    items = []
    for lt, lf in zip(text_lens, frame_lens):
        text = torch.cat([torch.tensor([2]), torch.randint(3, TEXT_VOCAB, (lt,), generator=g), torch.tensor([1])])
        items.append((text, torch.randint(0, EOS_CODE, (lf, K), generator=g)))
    return items


def run(model, items):
    b = collate(items)
    with torch.no_grad():
        logits, loss, per_cb = model(b["text"], b["codes"], frame_mask=b["frame_mask"])
    return logits, loss, per_cb


def test_shapes_and_finite_loss():
    model = make_model()
    items = make_items()
    logits, loss, per_cb = run(model, items)
    T = max(c.shape[0] for _, c in items) + 1
    assert logits.shape == (3, T, K, CODE_VOCAB_SIZE)
    assert torch.isfinite(loss) and per_cb.shape == (K,)


@pytest.mark.parametrize("prefix_lm", [True, False])
def test_padding_does_not_change_the_result(prefix_lm):
    """The bug behind the old --pad-prefix workaround: a clip must give the same logits alone and padded."""
    model = make_model(prefix_lm=prefix_lm)
    items = make_items()
    batch_logits = run(model, items)[0]
    for b, item in enumerate(items):
        alone = run(model, [item])[0][0]
        n = item[1].shape[0] + 1  # real frames + EOS
        assert torch.allclose(batch_logits[b, :n], alone[:n], atol=1e-4), f"item {b}"


def test_frames_only_see_the_past():
    model = make_model()
    text, codes = make_items()[0]
    j = 3
    changed = codes.clone()
    changed[j] = (codes[j] + 1) % EOS_CODE
    a, b = run(model, [(text, codes)])[0][0], run(model, [(text, changed)])[0][0]
    assert torch.allclose(a[:j], b[:j], atol=1e-5)  # frames before j: untouched
    assert torch.allclose(a[j, 0], b[j, 0], atol=1e-5)  # codebook 1 of frame j does not see frame j
    assert not torch.allclose(a[j + 1], b[j + 1])  # frame j is an input of frame j + 1


@pytest.mark.parametrize("prefix_lm", [True, False])
def test_prefix_lm_mask(prefix_lm):
    """With prefix_lm, early text positions see later text; without, they do not."""
    model = make_model(prefix_lm=prefix_lm)
    text, codes = make_items()[0]
    text2 = text.clone()
    text2[-2] = 3 if text[-2] != 3 else 4  # change the last symbol before SEP
    with torch.no_grad():
        h1 = model.temporal(text.unsqueeze(0), codes.unsqueeze(0))
        h2 = model.temporal(text2.unsqueeze(0), codes.unsqueeze(0))
    early_text_changed = not torch.allclose(h1[0, :3], h2[0, :3], atol=1e-6)
    assert early_text_changed == prefix_lm
    assert not torch.allclose(h1[0, -1], h2[0, -1])  # frames always see the whole text


def test_text_is_used():
    model = make_model()
    items = make_items()
    other = [(items[1][0], items[0][1])]
    assert not torch.allclose(run(model, items[:1])[1], run(model, other)[1])


def test_corruption_only_in_training():
    model = make_model(acoustic_noise=0.5, acoustic_drop=0.5)
    items = make_items()
    assert torch.equal(run(model, items)[0], run(model, items)[0])  # eval: deterministic, no corruption
    clean = make_model(acoustic_noise=0.0, acoustic_drop=0.0)
    clean.load_state_dict(model.state_dict())
    clean.train()  # dropout is 0 in these configs, so train mode == eval mode without corruption
    assert torch.allclose(run(clean, items)[0], run(model, items)[0], atol=1e-6)


def test_corrupt_statistics():
    model = make_model(acoustic_noise=0.3, acoustic_drop=0.2, semantic_noise=0.0)
    torch.manual_seed(1)
    codes = torch.randint(0, EOS_CODE, (64, 50, K))
    codes[:, -5:] = EOS_CODE  # EOS / padding frames
    n_ref = 10
    out, keep = model.corrupt(codes, n_ref=n_ref)
    assert torch.equal(out[:, :n_ref], codes[:, :n_ref])  # reference prompt untouched
    assert torch.equal(out[..., 0], codes[..., 0])  # semantic_noise = 0
    assert (out[:, -5:] == EOS_CODE).all()  # EOS untouched
    changed = (out[:, n_ref:-5, 1:] != codes[:, n_ref:-5, 1:]).float().mean().item()
    assert abs(changed - 0.3) < 0.02
    assert keep[:, :n_ref].all()
    assert abs((~keep[:, n_ref:]).float().mean().item() - 0.2) < 0.02


def test_greedy_generation_matches_forward():
    model = make_model()
    text = collate(make_items()[:1])["text"]
    codes, lengths, _ = model.generate(text, max_frames=6, temperature=0)
    T = int(lengths[0])
    assert T > 0
    with torch.no_grad():
        logits = model(text, codes[:, :T])[0][0]
    logits[:, 1:, EOS_CODE] = float("-inf")
    assert torch.equal(logits.argmax(-1), codes[0, :T])


def test_batched_generation_matches_single():
    """Left-padded batched generation gives each row what it would get alone."""
    model = make_model()
    items = make_items()
    batch_codes, batch_len, _ = model.generate(collate(items)["text"], max_frames=6, temperature=0)
    for b, item in enumerate(items):
        codes, length, _ = model.generate(collate([item])["text"], max_frames=6, temperature=0)
        assert int(length[0]) == int(batch_len[b])
        assert torch.equal(codes[0, : length[0]], batch_codes[b, : batch_len[b]])


def test_generation_stops_at_eos():
    model = make_model()
    with torch.no_grad():
        model.depth_transformer.out[0].weight.zero_()
    # all codebook-1 logits are 0 except EOS, which we make the largest
    model.depth_transformer.out[0] = torch.nn.Sequential(
        model.depth_transformer.out[0],
        _AddToEOS(),
    )
    _, lengths, stopped = model.generate(collate(make_items())["text"], max_frames=5, temperature=0)
    assert stopped.all() and (lengths == 0).all()


class _AddToEOS(torch.nn.Module):
    def forward(self, x):
        x = x.clone()
        x[:, EOS_CODE] += 1.0
        return x
