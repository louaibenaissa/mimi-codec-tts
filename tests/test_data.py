import torch

from tts.data.dataset import EOS_CODE, BucketBatchSampler, collate, load_corpus, split_indices
from tts.data.text_tokenizer import TextTokenizer
from tts.training.optim import lr_lambda


def test_tokenizer_bos_sep_and_roundtrip():
    tok = TextTokenizer.from_symbol_lists([list("hello world.")], "char")
    ids = tok.encode("Hello, World.")  # "," is unknown: dropped
    assert ids[0] == tok.bos_id and ids[-1] == tok.sep_id
    assert (tok.pad_id, tok.sep_id, tok.bos_id) == (0, 1, 2)
    assert tok.decode(ids) == "hello world."
    tok2 = TextTokenizer.from_dict(tok.to_dict())
    assert tok2.itos == tok.itos and tok2.frontend == "char"


def test_collate_layout():
    items = [(torch.tensor([2, 5, 6, 1]), torch.zeros(3, 8, dtype=torch.long)),
             (torch.tensor([2, 5, 1]), torch.ones(5, 8, dtype=torch.long))]
    b = collate(items)
    assert b["text"].tolist() == [[2, 5, 6, 1], [0, 2, 5, 1]]  # left-padded, SEP in the last column
    assert b["codes"].shape == (2, 6, 8)
    assert (b["codes"][0, 3] == EOS_CODE).all() and (b["codes"][1, 5] == EOS_CODE).all()
    assert b["frame_mask"].tolist() == [[True] * 4 + [False] * 2, [True] * 6]


def test_bucket_sampler_covers_every_index_once():
    lengths = torch.randint(10, 300, (1000,), generator=torch.Generator().manual_seed(0)).tolist()
    for drop_last in (True, False):
        s = BucketBatchSampler(lengths, batch_size=16, window=10, drop_last=drop_last)
        epoch1 = list(s)
        assert len(epoch1) == len(s)
        flat = [i for b in epoch1 for i in b]
        assert len(flat) == len(set(flat))
        if not drop_last:
            assert sorted(flat) == list(range(1000))
        epoch2 = list(s)
        assert epoch1 != epoch2  # reshuffled every epoch
    # batches hold similar lengths: much less padding than random batches (~1.8x here)
    padded = sum(len(b) * max(lengths[i] for i in b) for b in epoch1)
    assert padded / sum(lengths) < 1.2


def test_split_indices():
    tr, va = split_indices(100, 10, "random", seed=0)
    assert len(va) == 10 and len(tr) == 90 and not set(tr) & set(va)
    assert split_indices(100, 10, "random", seed=0) == (tr, va)
    tr, va = split_indices(100, 10, "tail")
    assert va == list(range(90, 100))


def test_load_corpus_both_formats(tmp_path):
    c1 = [torch.zeros(3, 8, dtype=torch.int16), torch.ones(2, 8, dtype=torch.int16)]
    torch.save({"ids": ["a", "b"], "texts": ["Hi", "yo"], "codes": c1}, tmp_path / "old.pt")
    torch.save({"ids": ["c"], "texts": ["ok"], "speakers": ["s1"],
                "codes_flat": torch.full((4, 8), 7, dtype=torch.int16), "lengths": torch.tensor([4])},
               tmp_path / "new.pt")
    corpus = load_corpus([tmp_path / "old.pt", tmp_path / "new.pt"], "char")
    assert corpus.ids == ["a", "b", "c"]
    assert [c.shape[0] for c in corpus.codes] == [3, 2, 4]
    assert corpus.speakers == ["old", "old", "s1"]
    assert corpus.symbols[0] == ["h", "i"]


def test_lr_schedules():
    assert lr_lambda(0, 10, 100) == 0.1  # warmup
    assert abs(lr_lambda(100, 10, 100) - 0.1) < 1e-9  # cosine ends at min_ratio
    wsd = [lr_lambda(s, 10, 100, schedule="wsd", decay_frac=0.2) for s in range(101)]
    assert all(v == 1.0 for v in wsd[10:80])  # stable
    assert wsd[80] == 1.0 and abs(wsd[100] - 0.1) < 1e-9 and wsd[90] < wsd[85]  # linear decay
