# mimi-codec-tts

A small text-to-speech model built from scratch in PyTorch, as a learning project.
It treats speech as a language-modeling problem over **audio tokens**: a pretrained neural codec
([Mimi](https://huggingface.co/kyutai/mimi)) turns audio into discrete codes, and a two-level transformer
(a **temporal transformer** plus a **depth transformer**, as in Moshi) learns to generate those codes from text.

**Status:** the full pipeline works end to end (tokenize → train → generate → decode), and the model
demonstrably reads the text. But generated speech is still barely intelligible. See [Results](#results-so-far)
and [Known issues](#known-issues-and-next-steps).

---

## Contents

1. [Architecture](#architecture)
2. [Data pipeline](#data-pipeline)
3. [Training](#training)
4. [Generation](#generation)
5. [Project layout](#project-layout)
6. [Setup and commands](#setup-and-commands)
7. [Results so far](#results-so-far)
8. [Known issues and next steps](#known-issues-and-next-steps)
9. [References](#references)

---

## Architecture

### Overview

```
text ──► char tokenizer ──┐
                          ▼
              [text tokens][SEP][frame 1][frame 2] ... [frame N][EOS]
                          │
                 TEMPORAL TRANSFORMER  (big, causal over time, one step per frame)
                          │ h_t  (one vector per frame)
                          ▼
                 DEPTH TRANSFORMER     (small, causal over the 8 codebooks of one frame)
                          │ c1 … c8
                          ▼
                 Mimi decoder ──► 24 kHz waveform
```

### 1. The codec: Mimi (pretrained, frozen, not trained here)

- **Encoder:** strided convolutions plus a few transformer layers turn 24 kHz audio into one
  512-dimensional vector every **80 ms**, i.e. **12.5 frames per second**.
- **Residual vector quantization (RVQ):** each frame vector becomes **8 integers**, one per codebook
  (2048 entries each). Codebook 1 picks the closest entry to the vector, codebook 2 quantizes the
  leftover error, and so on. Codebook 1 is distilled from a speech model (WavLM), so it carries
  **content** (which sound is said); codebooks 2–8 add finer and finer acoustic detail.
- **Decoder:** codes → waveform. Used only at generation time.

So 10 s of speech is 125 frames × 8 codes.

### 2. The token sequence

Each training example is one sequence:

```
[PAD … PAD][t1 t2 … tn][SEP][frame 1] … [frame N][EOS frame][pad frames …]
 left-pad   characters        audio frames (8 codes each)      right-pad
```

- **Text:** lowercase characters, one token each, ending with `SEP`.
- **Audio:** each frame is **one position** in the sequence, holding all 8 codes.
- **EOS frame:** an extra frame where every code is `2048` (one index past the real codebook),
  meaning "speech is over". The code vocabulary is therefore **2049**.
- **Reference prompt:** the design supports reference-voice frames between `SEP` and the target
  frames (`n_ref > 0`, for voice cloning), but LJSpeech is single-speaker, so **`n_ref = 0`** for now.

### 3. Temporal transformer (inside `TTSModel`)

A decoder-only causal transformer, the same building blocks as the earlier LLM project.

- **Inputs:** text tokens go through a text embedding (`padding_idx=0`). An audio frame enters as
  the **sum of its 8 code embeddings** (8 tables, one per codebook, `2049 × d_temporal`).
- **Body:** a stack of `TransformerBlock`s (pre-norm RMSNorm, attention with RoPE, SwiGLU MLP,
  residuals), then a final RMSNorm.
- **Output:** one hidden state `h` per position. It has **no output head** of its own: the depth
  transformer plays that role.
- **Which outputs are used:** the output at position *p* predicts position *p + 1*. So the target
  frames are predicted from `H[:, L + n_ref − 1 : L + T − 1]`, where `L` is the text length
  (including `SEP`) and `T` the number of audio frames. With `n_ref = 0`, the output at `SEP`
  predicts frame 1.

### 4. Depth transformer (`DepthTransformer`)

Generates the 8 codes of **one frame**, one codebook at a time, so that codebook *k* can depend on
codebooks *1 … k−1* of the same frame.

Why not simpler options:

| Option | Problem |
|---|---|
| 8 parallel heads on `h_t` | heads sample independently, so their choices don't match (e.g. a coarse "s" with an "f"-shaped correction) |
| Flatten to 8 positions per frame | 8× longer sequence, ~64× attention cost, 8× more big-model passes |
| **Depth transformer** | 1 big pass + 8 tiny passes per frame, and each codebook sees the previous ones |

Structure:

- `in_proj`: `d_temporal → d_depth`
- 7 code embeddings (codebooks 1–7; codebook 8 is never an input), `2049 × d_depth`
- a small stack of causal `TransformerBlock`s, then RMSNorm
- 8 output heads `Linear(d_depth, 2049, bias=False)`, head *k* reading step *k*

Its 8-step input for a frame with context `h_t`:

| Step | Input | Predicts |
|---|---|---|
| 1 | `h_t` | c1 |
| 2 | `h_t + emb(c1)` | c2 |
| … | … | … |
| 8 | `h_t + emb(c7)` | c8 |

**Training is fully parallel:** frames are folded into the batch (`(B, T, …) → (B·T, 8, …)`), since
each frame's depth sequence only needs its own `h_t` and its own codes.

### 5. Loss

- Cross-entropy for every (frame, codebook), with `reduction="none"`.
- Masked by `frame_mask` (real frames + the EOS frame), so padding frames don't count.
- Averaged **per codebook**, then combined with weights `[semantic_weight, 1, 1, 1, 1, 1, 1, 1]`
  (`semantic_weight = 5` by default), so codebook 1, which carries the words, drives training.
- `forward` returns `(logits, weighted_loss, per_codebook_loss)`.

### 6. Model size (current config)

| | Temporal | Depth |
|---|---|---|
| `d_model` | 512 | 256 |
| layers | 8 | 4 |
| heads | 8 | 4 |
| `d_ff` (SwiGLU, 8/3 × d, rounded to 64) | 1408 | 704 |
| vocab | 51 (text) | 2049 (codes + EOS) |
| `max_seq_len` | 512 | 8 |
| attention | `ModelConfig` default `attn_type` | same |

Total: **45.3M parameters**, of which ~16M are the code embedding tables and output heads.

---

## Data pipeline

### Dataset: LJSpeech 1.1

13,100 clips (1–10 s), ~24 h, one female speaker, public domain. `metadata.csv` provides a
normalized transcript (numbers and abbreviations spelled out), which is what we use.

### Steps

1. **Audio tokenization, offline, once** (`scripts/prepare_data.py`, using `tts/data/tokenize_audio.py`):
   load wav → resample 22.05 kHz → 24 kHz → Mimi encode with 8 quantizers → `(frames, 8)` codes stored as
   `int16`. Everything goes into one file, `data/ljspeech_mimi.pt` (ids, texts, codes).
2. **Text tokenizer** (`tts/data/text_tokenizer.py`, `CharTokenizer`): lowercase characters.
   `PAD = 0`, `SEP = 1`, characters from 2 (sorted, so IDs are stable). Built once from the dataset
   texts and saved to `data/vocab.json`; generation must load the same file. Unknown characters are
   dropped at encode time. Vocabulary: 51 symbols.
3. **Dataset** (`tts/data/dataset.py`, `TTSDataset`): returns `(text_ids, codes)` per clip.
   Split: the **last 100 clips** are validation, the rest (13,000) training.
4. **Collate** (`collate`): builds a batch dict
   - `text (B, L)`: **left-padded**, so `SEP` is the last column for every item and one slice
     index works for the whole batch;
   - `codes (B, T, 8)`: real frames, then one EOS frame, then padding;
   - `frame_mask (B, T)`: `True` for real frames + EOS.

---

## Training

`scripts/train.py`, with helpers in `tts/training/optim.py` and `tts/training/checkpoint.py`.

- **Optimizer:** AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only (not on norms/biases).
- **Schedule:** linear warmup (1,000 steps), then cosine decay to 10% of the peak lr (3e-4).
- **Other:** batch 32, gradient clipping at 1.0, bf16 autocast on CUDA, dropout 0.1, 20,000 steps.
- **Evaluation** every 500 steps: val loss total and per codebook.
- **Checkpoints:** `last.pt` at every evaluation; `best.pt` when the **codebook-1 val loss** improves.
  Each checkpoint stores the model, optimizer, both configs (as dicts), step and val loss.
- **Log:** printed and appended to `<out-dir>/train.log`.
- **Sanity mode:** `--overfit-one-batch` trains on a single batch; the loss must go from ~7.6
  (≈ ln 2049, random guessing) to ~0. If it doesn't, the model wiring is broken.

---

## Generation

`scripts/generate.py`:

1. Encode the text (`+ SEP`), optionally with `--pad-prefix N` PAD tokens in front (see Known issues).
2. For each new frame:
   - run the temporal transformer on `[text][frames so far]` and take the last hidden state
     (no KV cache: the whole sequence is recomputed each frame, which is fine at these lengths);
   - run the depth transformer step by step: sample c1 from `h`, append `h + emb(c1)`, sample c2,
     … up to c8. Sampling uses temperature (default 0.8) and top-k (default 50).
     EOS is only allowed on codebook 1;
   - stop if codebook 1 samples EOS, or at `--max-seconds`.
3. Decode the codes with Mimi and write a 24 kHz wav (`samples/out.wav` by default).

---

## Project layout

```
mimi-codec-tts/
├── pyproject.toml              # deps; torch/torchaudio from PyTorch's CUDA index
├── src/tts/
│   ├── models/
│   │   ├── attention.py        # MHA / GQA / MLA (from the LLM project)
│   │   ├── positional.py       # RoPE
│   │   ├── layers.py           # SwiGLU MLP, TransformerBlock(d_model, d_ff, attention)
│   │   ├── config.py           # ModelConfig dataclass + build_attention(cfg)
│   │   ├── depth.py            # DepthTransformer
│   │   └── tts_model.py        # TTSModel: temporal transformer + depth transformer + loss
│   ├── data/
│   │   ├── tokenize_audio.py   # Mimi: load_mimi, load_wav, encode, decode
│   │   ├── text_tokenizer.py   # CharTokenizer
│   │   └── dataset.py          # TTSDataset, collate, load_tokenizer, EOS_CODE, CODE_VOCAB_SIZE
│   └── training/
│       ├── optim.py            # build_optimizer, lr_lambda
│       └── checkpoint.py       # save_checkpoint
├── scripts/
│   ├── prepare_data.py         # LJSpeech → data/ljspeech_mimi.pt (+ --check round trip)
│   ├── train.py
│   ├── generate.py
│   ├── check_text_use.py       # diagnostic: does the model read the text?
│   └── check_generation.py     # diagnostic: padding dependence + generation/forward consistency
├── tests/
│   └── test_depth.py           # shapes, non-contiguous input, causality within a frame, frame independence
├── data/                       # (gitignored) LJSpeech, tokenized codes, vocab.json
└── checkpoints*/               # (gitignored)
```

Design rules: one component per file, low-level files never import high-level ones, the same
`ModelConfig` class configures both transformers (two instances), and the codec facts
(`n_codebooks`, code vocabulary) live outside it.

---

## Setup and commands

All commands from the project root (Windows `cmd` shown; same on Linux/macOS).

```cmd
:: environment (uv); pyproject.toml points torch at the CUDA index
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

:: 1. data: download LJSpeech-1.1 into data/, then
uv run python scripts/prepare_data.py --ljspeech-dir data/LJSpeech-1.1 --check   :: listen to the 2 wavs
uv run python scripts/prepare_data.py --ljspeech-dir data/LJSpeech-1.1

:: 2. training
uv run python scripts/train.py --overfit-one-batch --max-steps 300 --batch-size 4 --lr 1e-3
uv run python scripts/train.py --out-dir checkpoints_v2

:: 3. generation
uv run python scripts/generate.py --checkpoint checkpoints_v2/best.pt --pad-prefix 60 --temperature 0.6 --text "Hello world."

:: diagnostics
uv run python scripts/check_text_use.py --checkpoint checkpoints_v2/best.pt
uv run python scripts/check_generation.py --checkpoint checkpoints_v2/best.pt
uv run pytest tests -v
```

Hardware used: RTX 5060 Ti; ~10 s per 50 training steps at batch 32 (≈ 1 h for 20k steps).
Tokenizing LJSpeech takes minutes on the GPU (about an hour on CPU).

---

## Results so far

### Run 1: `checkpoints/` (50k steps, no dropout, all codebooks weighted equally)

- Overfit-one-batch check passed: loss 7.78 → 0.0003 in 250 steps.
- Best **average** val loss **4.954 at step 4,000**; then heavy overfitting:
  final train loss 0.035, final val loss 18.5.
- Generated audio: not intelligible, even on training sentences.

### Run 2: `checkpoints_v2/` (dropout 0.1, semantic weight 5, best by codebook-1 val loss)

Validation loss per codebook (cb1 … cb8):

| Step | cb1 val | all codebooks | cb1 train |
|---|---|---|---|
| 1,000 | 3.68 | 3.68 4.99 5.89 6.19 6.32 6.41 6.52 6.61 | ~3.6 |
| 1,500 | 2.90 | 2.90 4.43 5.56 5.93 6.12 6.24 6.37 6.48 | ~2.8 |
| 2,500 (best) | **2.12** | 2.12 4.13 5.19 5.68 5.91 6.09 6.24 6.36 | — |
| 5,000 | 3.19 | 3.19 4.07 4.82 5.27 5.67 5.88 6.11 6.25 | **0.19** |

- The coarse-to-fine RVQ structure is visible: loss rises steadily from codebook 1 to 8.
- **Codebook 1 overfits from ~step 2,500** (train 0.19 vs val 3.19 at step 5,000), while codebooks
  2–8 still improve on val. Run stopped at ~5,200 steps.

### Diagnostics (on the step-2,500 checkpoint)

- **The model reads the text** (`check_text_use.py`): with another clip's transcript, the val
  codebook-1 loss rises from 2.12 to 4.96 (gap 2.85 nats). Codebooks 2–8 barely change, as expected.
- **The model depends on left padding** (`check_generation.py`, codebook-1 val loss):

  | Condition | cb1 loss |
  |---|---|
  | padded batches (as in training) | 2.151 |
  | one clip, no padding (as in generation) | **2.760** |
  | one clip, 60 PAD tokens in front | 2.157 |

  PAD positions stay exactly zero through every layer (zero embedding, no biases), so their attention
  keys are zero. The model learned to use them as an **attention sink**. Generation had no padding,
  so it ran out of distribution.
- Generation with `--pad-prefix 60`: better, but still barely understandable.
- The generation/forward consistency check (test 2 of `check_generation.py`) has not yet been run on
  the real model (a device bug in the script was fixed afterwards).

---

## Known issues and next steps

1. **Attention padding mask (do first).** Make PAD tokens invisible to attention during training
   (a key-padding mask combined with the causal mask), so training and generation see the same
   thing. `--pad-prefix` is only a workaround. Alternative: an always-present BOS/sink token.
2. **Too little data for this model.** Codebook 1 is memorized after ~6 epochs, before the model has
   learned to generalize. Options:
   - *Squeeze LJSpeech:* smaller model, more dropout (0.2–0.3), lower `semantic_weight`. Cheap, small gains.
   - *More data (the real fix):* LibriTTS-R (~245 h in the clean subsets, ~585 h total, multi-speaker).
     This also enables **voice cloning** via reference-audio frames (`n_ref > 0`), which the model
     already supports. Codec language models are known to need far more than 24 h to learn alignment.
3. **Run test 2** of `check_generation.py` to confirm generation computes exactly what `forward` does.
4. **Speed:** a KV cache for the temporal transformer during generation (currently recomputed each frame).
5. **Tests:** a `test_tts_model.py` (shapes, finite loss, causality across frames, masked loss).
6. **Possible model improvements:** bidirectional attention over the text prefix (prefix-LM) or a small
   text encoder, phonemes instead of characters, a flow-matching acoustic head (Voxtral-style) for
   codebooks 2–8.

---

## References

- **Moshi / Mimi** (Kyutai, 2024): the Mimi codec and the temporal + depth transformer design used here.
- **RQ-Transformer** (Lee et al., 2022): the original temporal/depth split, for images.
- **VALL-E** (Microsoft, 2023): TTS as language modeling over codec tokens, voice cloning by prompting.
- **MusicGen** (Meta, 2023): comparison of ways to handle multiple codebooks.
- **SoundStream** (2021), **EnCodec** (2022): neural audio codecs with RVQ.
- **Fish Speech** (2024): the same idea ("Dual-AR") applied to TTS.
- **LJSpeech** (Keith Ito, 2017): dataset.