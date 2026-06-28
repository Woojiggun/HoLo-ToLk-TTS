# HoLo-ToLk (TTS) — a tokenizer-free HSL text-to-speech feasibility model

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Software DOI](https://img.shields.io/badge/DOI-pending-lightgrey.svg)](https://github.com/Woojiggun/HoLo-ToLk-TTS)
<!-- Replace the DOI badge above with the Zenodo badge once the release is minted. -->

> 🇰🇷 이 프로젝트는 개인 시간에 독립적으로 연구·공개한 오픈 연구 산출물입니다.
> 🇬🇧 This is an independent, open research project — researched and released on personal time.

**Built on:** [`hsl-embedding`](https://github.com/Woojiggun/hsl-embedding) (the byte-signal substrate)
· [`hsl-embedding-zero`](https://github.com/Woojiggun/hsl-embedding-zero) — `pip install hsl-embedding-zero`
(the zero-parameter encoder this model feeds bytes through).

> **The name:** **HoLo-ToLk** is the **speech line** (*ToLk* reads as "talk", stylized to match the
> **HoLo-ZeRo / HoLo-AuTo** family — and *tolk* means "interpreter" in Scandinavian / Dutch, fitting
> for speech and, later, speech-translation). **This repo is the TTS model, `HoLo-ToLk-TTS`.** The
> **STT** sibling is already public at [`HoLo-ToLk-STT`](https://github.com/Woojiggun/HoLo-ToLk-STT);
> a **unified** STT+TTS model will follow as a separate sibling repo as it firms up.

---

## What it is

A **works-demonstration** that the zero-parameter byte-signal substrate (`hsl-embedding-zero`)
enables **tokenizer-free text-to-speech**: UTF-8 text bytes are fed straight in as frozen HSL 27-D
features — **no tokenizer, no vocabulary, no learned input embedding / "input door"** — and a plain
AR transformer + HiFi-GAN turns them into a **natural-sounding human voice.**

This is the **output-side mirror** of the [`HoLo-ToLk-STT`](https://github.com/Woojiggun/HoLo-ToLk-STT)
work: STT is *audio-in* (and needed a spectral lens); TTS is *text-in* — and text is HSL's home turf,
because bytes already *are* the symbols, so no lens is needed on the input side.

The honest one-liner:

> **Tokenizer-free TTS on the HSL substrate:** text UTF-8 bytes → frozen HSL 27-D (no tokenizer /
> vocab / learned input door) → Pre-LN transformer → AR mel decoder + guided attention → HiFi-GAN →
> a **natural-sounding voice.** Held-out teacher-forced mel-L1 **0.296**, **multi-seed confirmed**
> (seeds 0–3 = 0.296 / 0.293 / 0.292 / 0.290, range **0.006**). **Single-speaker** (LJSpeech),
> **English.** A **feasibility / works demonstration** that HSL works as a tokenizer-free TTS input —
> **NOT** a multi-speaker or production TTS system, and **no SOTA claim.**

## The result

Held-out **teacher-forced mel-L1** (lower is better) on the LJSpeech held-out split, mel computed with
the jik876/HiFi-GAN-exact filterbank (so a pretrained HiFi-GAN vocodes the model's output directly).

| seed | held-out mel-L1 |
|---|---:|
| 0 | **0.296** |
| 1 | 0.293 |
| 2 | 0.292 |
| 3 | **0.290** |
| **mean** | **0.293** (range **0.006**) |

The four seeds land in a tight band (range 0.006), so the result is **not seed noise** — feeding text
as frozen HSL bytes, with **no tokenizer and no learned input embedding**, trains to a stable,
natural-sounding voice. The headline checkpoint released here is **seed 0 (mel-L1 0.296)**.

> **The genuine strength here is the natural voice** — guided attention makes the cross-attention go
> monotonic, the stop token fires, and the HiFi-GAN output is intelligible and natural to listen to.
> But it is still **one speaker** (LJSpeech) and a **feasibility demo**: the point is that HSL works as
> a tokenizer-free TTS input, **not** that this is a multi-speaker or production TTS system.

## How it works

```
 text (UTF-8 bytes)         e.g.  "hello world" -> [104, 101, 108, 108, 111, ...]
        │
   HSL substrate            hsl-embedding-zero  (frozen 27-D, 0 params; text = HSL's home, NO lens)
        │
   in-norm + text proj      LayerNorm(27) -> Linear(27 -> dim) + sinusoidal PE
        │
   Pre-LN Transformer       text encoder (4 layers, dim 384)   ──┐
        │                                                        │ (cross-attention memory)
   AR mel decoder           prenet -> causal self-attn -> cross-attn to text   <┘
        │                   + GUIDED ATTENTION loss (forces monotonic alignment)
        │                   -> mel_pre  +  stop token
   Postnet (conv residual)  -> mel_post     (80-bin log-mel, 22.05 kHz layout)
        │
   HiFi-GAN vocoder         speechbrain/tts-hifigan-ljspeech  -> 22050 Hz waveform
        │
   natural-sounding voice
```

- **Input substrate** — every UTF-8 text byte goes through the frozen, zero-parameter
  `hsl-embedding-zero` encoder (a multi-order derivative representation: Gray-code change-rate Δ,
  2nd-order Δ², boundary, exact bit-FFT, phase) — 27 dims/byte. For **text** this is used **without**
  any spectral lens: bytes already *are* the symbols, so HSL is its native home. There is **no
  tokenizer, no vocabulary, and no learned input embedding** — the only thing between raw bytes and
  the transformer is a `LayerNorm` + a single linear projection.
- **Text encoder** — a plain Pre-LN transformer encoder (4 layers, dim 384) over the projected HSL
  features + sinusoidal positional encoding.
- **AR mel decoder + guided attention** — an autoregressive decoder (Tacotron-style prenet → causal
  self-attention → cross-attention to the text memory) predicts the mel spectrogram frame by frame and
  emits a stop token. A **guided-attention loss** penalizes off-diagonal cross-attention, pushing the
  alignment monotonic so the model reads the text in order without skipping or repeating.
- **Postnet** — a 5-layer conv1d residual refines the predicted mel.
- **Vocoder** — the predicted 80-bin log-mel (22.05 kHz, jik876/HiFi-GAN-exact filterbank) is vocoded
  by the pretrained `speechbrain/tts-hifigan-ljspeech` HiFi-GAN into a natural-sounding waveform.

See [`tts_lens.py`](tts_lens.py) for the exact architecture and flags.

## Install

```bash
pip install hsl-embedding-zero zstandard soundfile librosa speechbrain torch torchaudio
```

`hsl-embedding-zero` pulls in `hsl-embedding` (the substrate) and `torch`. `soundfile` + `librosa`
handle audio/mel; `speechbrain` provides the pretrained HiFi-GAN vocoder for the natural voice
(`matplotlib` is optional, only for the mel-alignment PNGs during synthesis).

## Reproduce

Paths below use a **relative** `./data/ljspeech`. Set `--data <dir>` (or the `HOLO_DATA` env var) to
point anywhere. A CUDA GPU is recommended for training; synthesis runs on CPU (a few seconds per clip).

**1. Build the data** (rebuilds LJSpeech locally — see *Data* below; not redistributed here):

```bash
pip install -U datasets soundfile librosa zstandard numpy
python collect_ljspeech.py --probe                       # 3-row schema probe first (verify the HF source)
python collect_ljspeech.py --out ./data/ljspeech         # full pull (~2.6 GB stream)
# -> ./data/ljspeech/ljspeech_train.jsonl.zst    (~12.8k clips)
#    ./data/ljspeech/ljspeech_heldout.jsonl.zst  (~256 clips)
```

**2. Train** (guided-attention AR TTS, seed 0):

```bash
python tts_lens.py \
  --data ./data/ljspeech \
  --dim 384 --enc-layers 4 --dec-layers 4 --heads 6 --ff 1536 \
  --batch 24 --steps 40000 --ga-weight 1.0 --ga-sigma 0.2 --seed 0
# best held-out checkpoint -> ./data/ljspeech/tts_lens_best.pt  (rename to tts_lens_ga_best.pt to match the release)
```

**3. Synthesize** (free-run AR decode — the real TTS test, NOT teacher-forced).
**`--vocoder hifigan` is REQUIRED for the natural voice** (Griffin-Lim is a rough no-dependency fallback):

```bash
python tts_lens.py --synth --synth-n 5 --vocoder hifigan \
  --data ./data/ljspeech \
  --synth-ckpt ./data/ljspeech/tts_lens_ga_best.pt
# writes synth_*.wav (natural voice) + mel_*.png (alignment diagnostic) into ./data/ljspeech/synth/
# if a clip runs to the frame cap (stop not firing), lower the stop threshold: --synth-stop-thresh 0.2
```

Key knobs: `--vocoder hifigan|griffinlim` · `--synth-stop-thresh 0.2` · `--ga-weight` / `--ga-sigma`.

## Data

- **LJSpeech 1.1** — a **single-speaker, public-domain** English read-speech corpus (~24h, one female
  narrator). Held-out = every 50th clip (~256 clips), deterministic.
- Each clip is stored at **22.05 kHz mono FLAC** (lossless) alongside its text; mel targets are computed
  on the fly during training. Rows are JSON Lines, zstd-compressed:
  `{"text", "audio_flac_b64", "sr": 22050, "n_samples"}`.
- **The audio is NOT redistributed in this repo.** `collect_ljspeech.py` **rebuilds** it locally by
  streaming from the Hugging Face `MikhailT/lj-speech` dataset (split `full`). LJSpeech is public
  domain, but we still keep the rebuild-locally convention.

## Checkpoint

The frozen **seed-0** model (`tts_lens_ga_best.pt`, 40k steps, **mel-L1 0.296**, ~254 MB) is hosted on
the Hugging Face model repo, not in git:

- 🤖 **Model:** https://huggingface.co/ggunio/HoLo-ToLk-TTS *(weights uploaded there; see [`MODEL_CARD.md`](MODEL_CARD.md))*

Download it next to your data dir and point `--synth-ckpt` at it (see *Reproduce → 3*). The checkpoint
stores its own `config`, so `tts_lens.py` rebuilds the exact model on load.

## Try it

A live **Gradio demo** for the whole speech line is on Hugging Face:
**https://huggingface.co/spaces/ggunio/HoLo-ToLk**. It has **two tabs** — *Speech → Text (STT)* and
*Text → Speech (TTS)*. On the **TTS** tab you **type an English sentence** → the frozen `tts_lens` model
free-runs the AR mel decode → HiFi-GAN → a **natural-sounding voice** plays back. **Single-speaker
(LJSpeech), English.** It carries an honest banner: the genuine strength is the **natural voice**, but it
is **one speaker** and a **feasibility demo** — not production / multi-speaker TTS. CPU synthesis takes a
few seconds per sentence.

> The demo is a **combined** Space for the whole `HoLo-ToLk` line (both the STT and TTS halves on the
> way to a unified model), so the two separate models are easy to compare side by side.

## Scope (honest)

HoLo-ToLk-TTS is a **feasibility / works demonstration** from an independent, single-GPU project — a
possibility-proof that HSL is a viable **tokenizer-free TTS input**, **not** a production or
multi-speaker TTS system.

- **Single-speaker** (trained on LJSpeech, one narrator) — it speaks in that one voice; there is no
  speaker control or voice cloning.
- **English only** (LJSpeech English read speech) — other languages are not trained or evaluated.
- The **strength is the natural voice** (guided attention → monotonic alignment, stop token fires,
  HiFi-GAN output is intelligible and natural). But the headline metric is a **teacher-forced** mel-L1;
  free-run quality varies clip to clip and is best on clear, sentence-length input.
- This is a **possibility-proof**, **not** a claim of SOTA, naturalness benchmarks, or general
  superiority over dedicated TTS systems.

## Status & roadmap (honest)

**HoLo-ToLk** is the **speech line**; this repo (`HoLo-ToLk-TTS`) is its **TTS model**. The STT sibling
is already public, and a unified model is in progress:

- ✅ **STT — [`HoLo-ToLk-STT`](https://github.com/Woojiggun/HoLo-ToLk-STT) (public):** HSL substrate +
  spectral lens beats the mel baseline in the same char-CTC setup, multi-seed confirmed (CER 0.194 vs 0.213).
- ✅ **TTS — `HoLo-ToLk-TTS` (this repo):** text → HSL (no tokenizer) → AR mel decoder + guided attention
  → HiFi-GAN produces a **natural-sounding voice** (held-out mel-L1 0.296, multi-seed confirmed,
  seeds 0–3 = 0.296 / 0.293 / 0.292 / 0.290, range 0.006). Single-speaker, English, feasibility demo.
- 🚧 **Unified STT + TTS (separate sibling release, in progress):** folding both directions into ONE
  model is the hard open challenge. Keeping TTS free-run stable inside a shared model is genuinely
  difficult and **not solved yet** — but it is actively being worked on. **Not abandoned.**

Released honestly as the line develops — a possibility-proof, not a finished product.

## Acknowledgments

This is independent research — and, like most research today, it was done **with AI assistants**.
Developed in collaboration with **Claude Code** (Anthropic) and **Codex**: the HSL substrate, the
tokenizer-free input approach, and the experimental direction are the author's; the AI tools helped
with engineering, packaging, and review.

## License & citation

**License: [CC BY-NC 4.0](LICENSE) — © 2026 Jinhyun Woo (ggunio5782@gmail.com).**
Free to **share and adapt for non-commercial purposes**, with attribution to **Jinhyun Woo**.
**Commercial use is not permitted** (contact the author for commercial licensing). See [LICENSE](LICENSE).
The underlying **HSL substrate** ([`hsl-embedding`](https://github.com/Woojiggun/hsl-embedding)) is
licensed **separately under MIT** and stays free for any use, including commercial — only *this model*
is non-commercial.

```bibtex
@software{woo_holotolk_tts_2026,
  author = {Jinhyun Woo},
  title  = {HoLo-ToLk (TTS): a tokenizer-free HSL text-to-speech feasibility model},
  year   = {2026},
  url    = {https://github.com/Woojiggun/HoLo-ToLk-TTS}
}
```

<!-- Add a `doi = {10.5281/zenodo.XXXXXXXX}` line to the BibTeX above once the Zenodo release is minted. -->
