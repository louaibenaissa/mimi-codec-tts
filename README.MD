# mimi-codec-tts

A small text-to-speech model built from scratch in PyTorch, as a learning project.
It treats speech as a language-modeling problem over **audio tokens**: a pretrained neural codec
([Mimi](https://huggingface.co/kyutai/mimi)) turns audio into discrete codes, and a two-level transformer
(a **temporal transformer** plus a **depth transformer**, as in Moshi) learns to generate those codes from text.

**Status:** the full pipeline works end to end (tokenize → train → generate → decode). Trained on
LJSpeech alone (24 h), generated speech on held-out sentences is **mostly intelligible: 10.5% character
error rate** with Whisper (0.8% for real speech through the codec), up from "barely intelligible" before
run 3's fixes. See [Results](#results-so-far) and [Known issues](#known-issues-and-next-steps).

---

## Contents

1. [Architecture](#architecture)
2. [Data pipeline](#data-pipeline)
3. [Training](#training)
4. [Generation](#generation)
5. [Evaluation](#evaluation)
6. [Project layout](#project-layout)
7. [Setup and commands](#setup-and-commands)
8. [Results so far](#results-so-far)
9. [Known issues and next steps](#known-issues-and-next-steps)
10. [References](#references)

---

## Architecture

### Overview

```
text ──► char (or phoneme) tokenizer ──┐
                          ▼
              [BOS][text tokens][SEP][frame 1][frame 2] ... [frame N][EOS]
                          │
                 TEMPORAL TRANSFORMER  (big; text attends both ways, frames causally; one step per frame)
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
[PAD … PAD][BOS][t1 t2 … tn][SEP][frame 1] … [frame N][EOS frame][pad frames …]
 left-pad        characters          audio frames (8 codes each)      right-pad
```

- **Text:** `BOS`, then lowercase characters (or phonemes), one token each, ending with `SEP`.
  `BOS` is always the first real token: an attention sink that every sequence has, padded or not.
- **Padding is invisible:** PAD positions are masked out of attention (see below), so a clip computes
  the same thing alone (as in generation) as inside a padded batch (as in training).
- **Audio:** each frame is **one position** in the sequence, holding all 8 codes.
- **EOS frame:** an extra frame where every code is `2048` (one index past the real codebook),
  meaning "speech is over". The code vocabulary is therefore **2049**.
- **Reference prompt:** the design supports reference-voice frames between `SEP` and the target
  frames (`n_ref > 0`, for voice cloning), but LJSpeech is single-speaker, so **`n_ref = 0`** for now.

### 3. Temporal transformer (inside `TTSModel`)

A decoder-only transformer, the same building blocks as the earlier LLM project.

- **Inputs:** text tokens go through a text embedding (`padding_idx=0`). An audio frame enters as
  the **sum of its 8 code embeddings** (8 tables, one per codebook, `2049 × d_temporal`).
- **Body:** a stack of `TransformerBlock`s (pre-norm RMSNorm, attention with RoPE, SwiGLU MLP,
  residual dropout), then a final RMSNorm. Attention uses PyTorch's fused
  `scaled_dot_product_attention`.
- **Attention mask** (`TTSModel.attention_mask`), `True` = may attend:
  - keys at PAD positions are hidden;
  - **prefix-LM** (`prefix_lm=True`, default): text positions see the whole text, in both directions;
  - frames see all the text and the frames before them (causal);
  - every position sees itself, so PAD rows (never used) stay finite.
- **Output:** one hidden state `h` per position. It has **no output head** of its own: the depth
  transformer plays that role.
- **Which outputs are used:** the output at position *p* predicts position *p + 1*. So the target
  frames are predicted from `H[:, L + n_ref − 1 : L + T − 1]`, where `L` is the text length
  (including `BOS` and `SEP`) and `T` the number of audio frames. With `n_ref = 0`, the output at `SEP`
  predicts frame 1. The last frame (EOS) is never needed as an input, so it is not fed.

#### Input corruption (training only)

At generation, the temporal transformer is fed the model's **own sampled codes**. For codebooks 2–8
those are far from the real ones (their val losses are 4–6 nats, close to the ~7 nats of guessing
from code frequencies), while training fed it the real codes. That mismatch hurts generation, and the
exact acoustic codes also let the model **memorize clips** (8 codes per frame are close to a unique
fingerprint of a clip and position). So during training the temporal input (never the targets) is corrupted:

- `acoustic_noise` (0.2): each codebook 2–8 code is replaced by a uniform random code with this probability;
- `acoustic_drop` (0.1): codebooks 2–8 are removed from a frame's input sum with this probability;
- `semantic_noise` (0.0): the same as `acoustic_noise`, for codebook 1.

EOS/padding codes and reference-prompt frames (`n_ref`) are never corrupted. In eval mode nothing is.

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
  (`semantic_weight = 2` by default, was 5: a large weight mostly sped up the memorization of codebook 1).
- `forward(text, codes, n_ref, frame_mask, input_codes=None)` returns
  `(logits, weighted_loss, per_codebook_loss)`. `input_codes` overrides what the temporal transformer
  is fed (used by the diagnostics); targets are always `codes`.

### 6. Configuration and model size

`ModelConfig` configures one transformer stack (two instances: temporal, depth); `TTSConfig` holds what
belongs to the model as a whole (`n_codebooks`, `pad_id`, `semantic_weight`, `prefix_lm`, input corruption).
Default sizes (all are `train.py` flags):

| | Temporal | Depth |
|---|---|---|
| `d_model` | 512 | 256 |
| layers | 8 | 4 |
| heads | 8 | 4 |
| `d_ff` (SwiGLU, 8/3 × d, rounded to 64) | 1408 | 704 |
| vocab | 52 (text, char front-end) | 2049 (codes + EOS) |
| `max_seq_len` | `--max-text-len` + `--max-frames` = 506 | 8 |
| dropout (attention, residual, input embeddings) | 0.1 | 0.1 |

Total: **45.3M parameters**, of which ~16M are the code embedding tables and output heads.

### 7. Generation (`TTSModel.generate`)

Batched: texts are left-padded exactly as in training (padding is masked, so this is exact). For each
new frame, the temporal transformer runs on `[text][frames so far]` (no KV cache: the whole sequence is
recomputed, fine at these lengths), then `DepthTransformer.sample` draws c1 … c8 one codebook at a time
with temperature and top-k. EOS is only allowed on codebook 1; a row that emits it is finished, and
generation stops when every row is.

---

## Data pipeline

### Datasets

- **LJSpeech 1.1:** 13,100 clips (1–10 s), ~24 h, one female speaker, public domain. `metadata.csv`
  provides a normalized transcript (numbers and abbreviations spelled out), which is what we use.
- **LibriTTS-R** (supported, the planned next step): ~245 h in `train-clean-100` + `train-clean-360`,
  ~555 h with `train-other-500`, ~2,300 speakers, 24 kHz, a `<utt>.normalized.txt` next to each wav.

### Steps

1. **Audio tokenization, offline, once** (`scripts/prepare_data.py`, using `tts/data/tokenize_audio.py`):
   load wav → resample to 24 kHz if needed → Mimi encode with 8 quantizers → `(frames, 8)` codes stored as
   `int16`. One `.pt` file per corpus: ids, texts, speakers, `codes_flat` (all frames) + `lengths`
   (one tensor for the whole corpus, much faster to load than one per clip). The older
   `data/ljspeech_mimi.pt` (a list of tensors) still loads.
2. **Text tokenizer** (`tts/data/text_tokenizer.py`, `TextTokenizer`): `PAD = 0`, `SEP = 1`, `BOS = 2`,
   symbols from 3 (sorted, so IDs are stable). Front-ends: `char` (lowercase characters, 49 symbols on
   LJSpeech) or `phoneme` (ARPAbet from `g2p_en`, optional dependency; cached next to the corpus file).
   Built from the corpus at the start of training and **stored in every checkpoint**, so generation can
   never use a different vocabulary. Unknown symbols are dropped at encode time.
3. **Dataset** (`tts/data/dataset.py`): `load_corpus` reads and concatenates one or more corpus files;
   `split_indices` holds out a **seeded random 300 clips** for validation (`--val-split tail` = the old
   "last 100 clips", all from chapter LJ050). Clips longer than `--max-text-len` tokens or
   `--max-frames` frames are skipped. The val clip ids are saved in the checkpoints.
4. **Collate** (`collate`): builds a batch dict
   - `text (B, L)`: **left-padded**, so `SEP` is the last column for every item and one slice
     index works for the whole batch;
   - `codes (B, T, 8)`: real frames, then one EOS frame, then padding;
   - `frame_mask (B, T)`: `True` for real frames + EOS.
5. **Length-bucketed batches** (`BucketBatchSampler`): shuffle, sort windows of 50 batches by length,
   cut them into batches, shuffle the batches. Random batches were 35% padding.

---

## Training

`scripts/train.py` (`--help` lists every flag), with helpers in `tts/training/`.

- **Optimizer:** AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only (not on norms/biases).
- **Schedule:** linear warmup (1,000 steps), then `--schedule cosine` (default: cosine decay to 10% of
  the peak lr 3e-4 at `--max-steps`, default 10,000) or `--schedule wsd` (warmup-stable-decay:
  constant, then a linear decay over the last `--decay-frac` of the steps). Size `--max-steps` to the
  run: the old "best" checkpoint was taken at peak lr, never annealed.
- **Other:** batch 32, gradient clipping at 1.0, bf16 autocast on CUDA, dropout 0.1, input corruption
  (see the architecture section).
- **Evaluation** every 500 steps, on the val set **and** on a fixed 300-clip training subset
  (`tts/training/probes.py`):
  - `cb1`: teacher-forced codebook-1 loss;
  - `cb1 (gen)`: the same with codebooks 2–8 of the input replaced by the model's own samples, i.e.
    what generation feeds back. Closer to generation quality than the plain loss;
  - a train–val gap means memorization.
- **Checkpoints:** `last.pt` at every evaluation; `best.pt` when **val `cb1 (gen)`** improves. Each
  stores the model, optimizer, scheduler, the three configs, the tokenizer, the val clip ids, the
  metrics and the args. Written to a `.tmp` file first, so an interrupted save never corrupts one.
  `--resume <out-dir>/last.pt` continues a run (same split, same configs).
- **Log:** printed and appended to `<out-dir>/train.log`.
- **Sanity mode:** `--overfit-one-batch` trains on a single batch with dropout and input corruption
  off; the loss must go from ~7.6 (≈ ln 2049, random guessing) to ~0. If it doesn't, the wiring is broken.

---

## Generation

`scripts/generate.py`: loads the model **and its tokenizer** from the checkpoint, generates all
`--text` values as one batch with `TTSModel.generate` (temperature 0.8, top-k 50 by default, stops at
EOS or `--max-seconds`), decodes with Mimi and writes 24 kHz wavs (`samples/out.wav` by default).
The old `--pad-prefix` workaround is gone: padding no longer changes anything.

## Evaluation

- `scripts/eval_cer.py`: **intelligibility**. Generates held-out sentences, transcribes them with Whisper
  (`openai/whisper-base.en` by default, downloaded on first use), reports the character error rate (CER)
  after Whisper's English normalizer. It also transcribes the *real* codes decoded by Mimi: that CER is
  the floor set by the codec + ASR. `--split train` scores training sentences: train CER ≪ val CER =
  memorization.
- `scripts/diagnose.py`: all probes (`clean`, `gen`, `wrong_text`, `random_ac`) on val and train clips,
  plus two invariance checks: padded batches vs one clip at a time, and greedy generation vs. the
  training forward.

---

## Project layout

```
mimi-codec-tts/
├── pyproject.toml              # deps; torch/torchaudio from PyTorch's CUDA index
├── src/tts/
│   ├── models/
│   │   ├── attention.py        # MHA / GQA / MLA on scaled_dot_product_attention, optional bool mask
│   │   ├── positional.py       # RoPE
│   │   ├── layers.py           # SwiGLU MLP, TransformerBlock(d_model, d_ff, attention, dropout)
│   │   ├── config.py           # ModelConfig, TTSConfig, build_attention(cfg)
│   │   ├── sampling.py         # sample_logits (temperature, top-k)
│   │   ├── depth.py            # DepthTransformer (+ sample: one frame, codebook by codebook)
│   │   └── tts_model.py        # TTSModel: mask, input corruption, temporal pass, loss, generate
│   ├── data/
│   │   ├── tokenize_audio.py   # Mimi: load_mimi, load_wav, encode, decode
│   │   ├── text_tokenizer.py   # TextTokenizer (char / phoneme front-ends, BOS)
│   │   └── dataset.py          # load_corpus, split_indices, TTSDataset, collate, BucketBatchSampler
│   └── training/
│       ├── optim.py            # build_optimizer, lr_lambda (cosine / wsd)
│       ├── checkpoint.py       # save_checkpoint, load_checkpoint
│       └── probes.py           # teacher-forced losses under clean / generation-like / corrupted inputs
├── scripts/
│   ├── prepare_data.py         # LJSpeech or LibriTTS(-R) → one .pt corpus file (+ --check round trip)
│   ├── train.py
│   ├── generate.py
│   ├── eval_cer.py             # intelligibility: generate → Mimi → Whisper → CER
│   └── diagnose.py             # probes + padding invariance + generation/forward consistency
├── tests/                      # attention vs. a reference, depth, TTS model (padding invariance,
│                               # causality, prefix-LM, corruption, generation), data, lr schedules
├── data/                       # (gitignored) corpora, tokenized codes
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
uv run python scripts/prepare_data.py --dataset ljspeech --root data/LJSpeech-1.1 --check   :: listen to the 2 wavs
uv run python scripts/prepare_data.py --dataset ljspeech --root data/LJSpeech-1.1 --out data/ljspeech_mimi.pt
::    LibriTTS-R (download the subsets into data/LibriTTS_R/ first)
uv run python scripts/prepare_data.py --dataset libritts --root data/LibriTTS_R/train-clean-100 data/LibriTTS_R/train-clean-360 --out data/libritts_r_clean.pt

:: 2. training
uv run python scripts/train.py --overfit-one-batch --max-steps 300 --batch-size 4 --lr 1e-3
uv run python scripts/train.py --out-dir checkpoints_v3
uv run python scripts/train.py --data data/libritts_r_clean.pt --out-dir checkpoints_libri --max-steps 100000
uv run python scripts/train.py --out-dir checkpoints_v3 --resume checkpoints_v3/last.pt

:: 3. generation
uv run python scripts/generate.py --checkpoint checkpoints_v3/best.pt --text "Hello world." --text "A second sentence."

:: evaluation and diagnostics
uv run python scripts/eval_cer.py --checkpoint checkpoints_v3/best.pt
uv run python scripts/diagnose.py --checkpoint checkpoints_v3/best.pt
uv run pytest tests -v

:: optional: phonemes instead of characters (then add --text-frontend phoneme to train.py)
uv add g2p_en
uv run python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng'); nltk.download('cmudict')"
```

Hardware used: RTX 5060 Ti (16 GB). Default model at batch 32: ~6.3 s per 50 steps (was ~10 s before
SDPA + length bucketing), ~22 min for 10k steps, ~7.7 GB of VRAM. Tokenizing LJSpeech takes minutes
on the GPU (about an hour on CPU). Checkpoints from before the BOS/mask change (`checkpoints/`,
`checkpoints_v2/`) need commit `feae0d8`.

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

### Diagnostics (on the run-2 step-2,500 checkpoint)

(`check_text_use.py` and `check_generation.py` have since been merged into `scripts/diagnose.py`.)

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
- **The model memorized clips through their acoustic codes.** The training loss dropped in steps exactly
  at each epoch boundary (406 steps/epoch) and crept up within each epoch: the loss on a clip depended on
  how recently that clip was seen. Probing the temporal input (`tts/training/probes.py`, codebook-1 loss):

  | Temporal input | train | val |
  |---|---|---|
  | real codes (training metric) | 0.96 | 2.11 |
  | codebooks 2–8 replaced by the model's own samples (what generation feeds back) | 2.53 | 2.50 |
  | codebooks 2–8 replaced by random codes | 5.16 | 4.93 |

  With its own acoustic samples, the train advantage vanished: the exact codebook 2–8 codes were the key
  to memorized clips (8 codes per frame are close to a unique fingerprint). And generation-like inputs
  cost 0.4 nats on val, before any error compounding: generation was worse than the val loss said.

### Run 3: `checkpoints_v3/` (all the fixes, 10k steps, ~22 min)

Changes vs. run 2: PAD masked out of attention + BOS sink, prefix-LM over the text, input corruption
(`acoustic_noise` 0.2, `acoustic_drop` 0.1), residual + embedding dropout 0.1, `semantic_weight` 2,
cosine schedule sized to the run (10k steps), length-bucketed batches. Same 45.3M model, same 100 val
clips as run 2 (`--val-split tail`) for a fair comparison.

| Codebook-1 loss (val) | run 2 best (step 2,500) | run 3 (step 10,000) |
|---|---|---|
| teacher-forced | 2.11 | **1.25** |
| generation-like input (`gen`) | 2.50 | **1.44** |
| wrong transcript | 4.97 | 6.80 |
| random codebook 2–8 input | 4.93 | **2.02** |
| train–val gap (teacher-forced) | 1.15 | 0.48 |

- Val loss improved at every eval up to the end; no overfitting turn like run 2's. Training loss no
  longer drops in steps at epoch boundaries.
- The model leans on the text much more (wrong transcript: +5.5 nats, was +2.9) and is robust to
  garbage acoustic input (random codes: +0.8 nats, was +2.8).
- **Intelligibility** (`eval_cer.py`, 100 val sentences, temperature 0.8): **CER 10.5%** (Mimi resynthesis
  of the real codes: 0.8%); all 100 stop with EOS; duration 1.03× the real one. On 100 *training*
  sentences: CER 11.9%, so no memorization at the generation level. Typical errors are near-homophones
  ("disadmaze" for "designate", "personal" for "personnel").
- Padded vs. alone: identical (max logit difference 4e-5). Greedy generation matches the training
  forward 100%.
- Some memorization is left (train 0.77 vs. val 1.25): more data is the next step.

---

## Known issues and next steps

Done: attention padding mask + BOS sink, prefix-LM, generation/forward consistency check (100% match),
`test_tts_model.py`, input corruption, an annealed schedule, residual dropout, a CER metric.

1. **More data (the real fix).** 24 h is enough for TTS models with explicit alignment (Tacotron 2,
   FastSpeech 2, VITS), but a decoder-only codec LM has to discover the alignment itself, which takes
   far more data. `prepare_data.py --dataset libritts` and multi-file `--data` are ready for LibriTTS-R.
   Estimates on the RTX 5060 Ti with the default 45M model: tokenizing ~1–3 h; one epoch ≈ 10 min for the
   clean 245 h, ≈ 25 min for all 555 h; 100k steps ≈ 3.5 h.
2. **Voice prompt for multi-speaker data.** The model supports reference frames (`n_ref > 0`) but the data
   pipeline does not build them yet: take ~3 s from *another* clip of the same speaker (`Corpus.speakers`)
   as the prompt. Without it, a LibriTTS-trained model picks a random voice (fine for intelligibility).
3. **Phonemes** (`--text-frontend phoneme`, needs `g2p_en`): implemented but not tested here.
4. **Acoustic delay** (Moshi): shift codebooks 2–8 one frame later than codebook 1, so the acoustic codes
   of frame t are predicted knowing the content of frame t + 1. Better acoustic codes = less garbage fed back.
5. **Scale up** (~120M: temporal 768 × 12 layers, depth 384 × 6) only once train and val track each other
   on the bigger dataset; on 24 h a bigger model just memorizes faster. Fits in 16 GB at batch 32 in bf16.
6. **Speed:** a KV cache for generation (currently recomputed each frame); `torch.compile` (needs Triton:
   `triton-windows` on native Windows, or WSL2).
7. **Further out:** a small text encoder, a flow-matching acoustic head (Voxtral-style) for codebooks 2–8.

---

## References

- **Moshi / Mimi** (Kyutai, 2024): the Mimi codec and the temporal + depth transformer design used here.
- **RQ-Transformer** (Lee et al., 2022): the original temporal/depth split, for images.
- **VALL-E** (Microsoft, 2023): TTS as language modeling over codec tokens, voice cloning by prompting.
- **MusicGen** (Meta, 2023): comparison of ways to handle multiple codebooks.
- **SoundStream** (2021), **EnCodec** (2022): neural audio codecs with RVQ.
- **Fish Speech** (2024): the same idea ("Dual-AR") applied to TTS.
- **LJSpeech** (Keith Ito, 2017): dataset.