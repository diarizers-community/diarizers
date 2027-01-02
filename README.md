# 🤗 Diarizers — Open-Source ASR, Forced Alignment, Speaker Diarization, and DiarizationLM

[![Python package](https://github.com/diarizers-community/diarizers/actions/workflows/pythonapp.yml/badge.svg)](https://github.com/diarizers-community/diarizers/actions/workflows/pythonapp.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI Version](https://img.shields.io/pypi/v/diarizers.svg)](https://pypi.org/project/diarizers/)
[![Python Versions](https://img.shields.io/pypi/pyversions/diarizers.svg)](https://pypi.org/project/diarizers/)
[![Downloads](https://static.pepy.tech/badge/diarizers)](https://www.pepy.tech/projects/diarizers)
[![arxiv](https://img.shields.io/badge/arXiv-2401.03506-blue.svg)](https://arxiv.org/abs/2401.03506)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/diarizers-community/diarizers/blob/main/examples/diarizers_colab_quickstart.ipynb)
[![E4B-v2](https://img.shields.io/badge/Hugging_Face-DiarizationLM--Gemma--4--E4B--v2-blue.svg)](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v2)
[![12B-v1](https://img.shields.io/badge/Hugging_Face-DiarizationLM--Gemma--4--12B--v1-green.svg)](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1)
[![Audio Demo Space](https://img.shields.io/badge/Audio_Demo-spaces%2Fdiarizers-blue.svg)](https://huggingface.co/spaces/diarizers-community/diarizers)
[![Text Demo Space](https://img.shields.io/badge/Text_Demo-DiarizationLM--GGUF-blue.svg)](https://huggingface.co/spaces/diarizers-community/DiarizationLM-GGUF)

**`diarizers`** (`v2.0.0`) is a unified, self-contained **100% Apache-2.0** (zero Hugging Face token required out of the box!) Python library and CLI for end-to-end **multilingual speaker-attributed ASR, offline & streaming diarization, speaker-change detection, and DiarizationLM**:

1. **Zero-Token Apache-2.0 `FlaxSegment` (`diarizers.flaxsegment_backend`)**: Standalone pure-PyTorch + optional zero-PyTorch ONNX (`onnxruntime`) loader supporting all 6 `FlaxSegment` 50 Hz (500 frames / 10s) powerset + `<st>` SCD architectures (`whisper_enc_powerset`, `eres2_conformer_seg`, `fbank_conformer_base`, `fbank_conformer_small`, `fbank_conformer_causal`, `sincnet_bilstm`), replacing gated `pyannote/segmentation-3.0` as the new default (`flaxsegment-whisper-tiny-enc-powerset`) while keeping `segmentation_model="pyannote/segmentation-3.0"` 100% backward-compatible.
2. **Open `ScdLoss`, `Whisper-SCD`, `Turn-to-Diarize` & `SpectralCluster v1.1` (`diarizers.scd_loss`, `diarizers.turn_to_diarize`, `diarizers.spectral`)**: Reusable PyTorch `ScdLoss` (arXiv:2211.06482) with token-level FA/FR weighting and N-best MWER expected edit-distance risk for Hugging Face `transformers`/Whisper fine-tuning, `WhisperSCDASR` (`<st>` turn boundary emission), `TurnToDiarizeDiarizer` (ICASSP 2022 per-turn `FlaxSpeaker`/`ECAPA` embeddings + 100% hard-constrained [`SpectralCluster v1.1`](https://github.com/wq2012/SpectralCluster) backend with pure-NumPy far-field VBx, enrolled speaker matching, and overlap `predict_proba`), and Hybrid Powerset + `<st>` SCD boundary fusion (`fuse_powerset_with_scd`).
3. **Low-Latency Causal Streaming (`diarizers.streaming`)**: Chunk-by-chunk `StreamingDiarizer` combining strictly causal `fbank_conformer_causal` + incremental cosine speaker centroids with EMA updates and periodic Hungarian-stabilized global re-clustering (`profile="streaming"`).
4. **Fast Multilingual ASR, Forced Alignment & `DiarizationLM` (`diarizers.asr`, `forced_alignment`, `llm`, `alignment`)**: `FasterWhisperWordASR` (`4–8×` faster) / `WhisperWordASR` / `AudioCppASR` + `Qwen3-ForcedAligner-0.6B` + `DiarizationLM-Gemma-4-12B-v1` / `E4B-v2` (CPU/CUDA GGUF, `bfloat16`, `4-bit`/`8-bit` `bitsandbytes`) + Myers bit-parallel `TPST` / `LG-TPST`.
5. **Drop-In Adapters, Diagnostics & Exact Evaluation (`diarizers.adapters`, `cli`, `evaluation`)**: One-line `refine_whisperx`, `refine_pyannote`, `refine_rttm`, `diarizers doctor` readiness diagnostics, Hybrid Overlap-Aware RTTM export, and exact continuous-time **DER / JER** and **WER / WDER / cpWER / SpkCntMAE / SCD F1**.

## Table of Contents

* [Quickstart](#quickstart)
* [Drop-In Adapters for WhisperX & pyannote.audio](#drop-in-adapters-for-whisperx--pyannoteaudio)
* [Pipeline Profiles (Choosing the Best Config)](#pipeline-profiles-choosing-the-best-config)
* [Architecture](#architecture)
* [Benchmark Results](#benchmark-results)
* [Usage Guide](#usage-guide)
* [Pretrained Models on Hugging Face](#pretrained-models-on-hugging-face)
* [Version History](#version-history)
* [Repository Structure & Testing](#repository-structure--testing)
* [Citation](#citation)
* [Appendix](#appendix)

---

## Quickstart

### Installation

```bash
# Recommended full inference install (Faster-Whisper + Forced Aligner + Media/PyAV + GGUF LLM)
pip install -U "diarizers[all]"

# Or pick only the extras you need:
pip install -U "diarizers[fast-asr,llm]"    # 4-8x faster CTranslate2 Whisper + GGUF LLM
pip install -U "diarizers[align,llm]"       # Qwen3-ForcedAligner + GGUF LLM
pip install -U "diarizers[gpu-quant]"       # 4-bit / 8-bit bitsandbytes HF GPU quantization
pip install -U "diarizers[train]"           # LoRA SFT fine-tuning (transformers>=5, peft, trl)

# Minimal core install (Whisper ASR + Acoustic Diarization + TPST/LG-TPST + DER/JER/WDER)
pip install -U diarizers
```

*(Any `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.opus`, `.webm`, `.aac`, `.flac`, or `.wav` input is decoded automatically via `soundfile` with zero-temp-file `ffmpeg`, `av`, and `torchaudio` fallbacks. If [`audio.cpp`](https://github.com/audio-cpp/audio.cpp)'s `audiocpp_cli` is on `PATH` or set via `DIARIZERS_AUDIOCPP_CLI`, `Qwen3ForcedAligner(backend="auto")` automatically uses `qwen3-forced-aligner-0.6b-f16.gguf` on CPU without needing `qwen-asr`.)*

### Python One-Liner

```python
import diarizers

# Default ("best-quality"): Whisper-large-v3-turbo (auto-uses faster-whisper if installed) +
# Qwen3-ForcedAligner-0.6B + FlaxSpeaker-XL-Diar-Adapt + DiarizationLM-Gemma-4-12B-v1
# Auto-detects language (EN/ZH/JA/ES/FR/...) and preserves capitalization & punctuation!
pipe = diarizers.DiarizersPipeline.from_pretrained()

# Consumer 12-16 GB GPU (e.g. Colab T4 / RTX 3060 / 4070) — offloads 12B Q4_K_M GGUF to VRAM:
# pipe = diarizers.DiarizersPipeline.from_pretrained(profile="max", device="cuda:0", llm_backend="gguf")

# Or 4-bit bitsandbytes HF quantization on GPU (requires transformers>=5.0 + diarizers[gpu-quant]):
# pipe = diarizers.DiarizersPipeline.from_pretrained(profile="best-quality", device="cuda:0", llm_quantization="4bit")

# 16 GiB RAM CPU laptops (~7.6 GiB RAM, 2x faster LLM):
# pipe = diarizers.DiarizersPipeline.from_pretrained(profile="fast")

transcript = pipe("meeting.mp4", num_speakers=None)  # Auto-detects language & 1..10 speakers

print(transcript.language)                                               # e.g. "en", "zh", "ja", "es"
print(transcript.to_diarized_text())                                     # "<speaker:1> Hello, Laura! ... <speaker:2> Hi, Tom!"
print(transcript.to_diarized_text(preserve_punctuation=False))           # Normalized lowercase for WDER/eval
print(transcript.to_rttm(recording_id="session_01"))                     # Overlap-aware Hybrid RTTM (default)
print(transcript.to_rttm(recording_id="session_01", allow_overlap=False))# Non-overlapping RTTM (7.27% NIST DER)
print(transcript.to_srt())                                               # Punctuated SRT subtitles with [Speaker k]
print(transcript.to_vtt())                                               # Punctuated WebVTT subtitles
```

### CLI Quickstart

```bash
# Verify your environment, GPU/ONNX acceleration, and zero-token Apache-2.0 readiness:
diarizers doctor

# Default best-quality end-to-end inference (100% Apache-2.0 FlaxSegment, zero HF token):
diarizers run --audio meeting.m4a --output-rttm out.rttm --output-srt out.srt

# Hybrid FlaxSegment + Whisper-SCD <st> boundary fusion + DiarizationLM-E4B-v2:
diarizers run --audio meeting.wav --profile hybrid-scd --output-rttm hybrid.rttm

# Fast joint Whisper-SCD + Turn-to-Diarize constrained spectral clustering:
diarizers run --audio meeting.wav --profile turn-to-diarize --output-rttm t2d.rttm

# Causal low-latency streaming diarization profile:
diarizers run --audio meeting.wav --profile streaming --output-rttm stream.rttm

# Legacy pyannote/segmentation-3.0 baseline (100% backward-compatible):
diarizers run --audio meeting.wav --segmentation-model pyannote/segmentation-3.0

# Refine existing WhisperX JSON or pyannote RTTM outputs with DiarizationLM in one command:
diarizers refine --whisperx-json whisperx_out.json --output-json refined.json --split-segments
diarizers refine --rttm pyannote.rttm --transcript-json words.json --output-rttm refined.rttm --output-srt refined.srt

# Evaluate exact continuous-time DER & JER (Strict, or add --collar 0.25 --skip-overlap for NIST):
diarizers evaluate --ref-rttm ref.rttm --hyp-rttm out.rttm
```

---

## Drop-In Adapters for WhisperX & pyannote.audio

Already using [`WhisperX`](https://github.com/m-bain/whisperX) or [`pyannote.audio`](https://github.com/pyannote/pyannote-audio)? Add **`DiarizationLM` + `LG-TPST`** speaker boundary refinement in **one line of code** without replacing your existing stack:

```python
import diarizers

# 1. Refine any WhisperX output dict (preserves timestamps, punctuation, scores & SPEAKER_XX labels)
refined_wx = diarizers.refine_whisperx(
    whisperx_result,
    device="cuda:0",                         # or "cpu" (auto-uses Q4_K_M GGUF)
    split_segments_on_speaker_change=True,   # cleanly splits mid-segment speaker turns
)

# 2. Refine any pyannote.core.Annotation + word-timestamped transcript
transcript = diarizers.refine_pyannote(pyannote_annotation, whisperx_result)
print(transcript.to_diarized_text())
refined_ann = transcript.to_pyannote_annotation()  # Back to pyannote.core.Annotation

# 3. Refine any RTTM file + transcript JSON / word list
transcript = diarizers.refine_rttm("pyannote.rttm", words_or_whisperx_dict)
```

---

## Pipeline Profiles (Choosing the Best Config)

Use `profile=...` (Python) or `--profile ...` (CLI) to trade off accuracy, speed, and memory:

| Profile | Aliases | Word Aligner (`Stage 1.5`) | Acoustic Diarizer (`v2.0.0` Apache-2.0) | DiarizationLM (`Stage 4`) | Verified Highlight (`v2.0.0`) | Best For |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`"max"`** | `fusion`, `gpu` | **`Qwen3-ForcedAligner-0.6B`** *(ON)* | **`FlaxSegment` + `FlaxSpeaker-XL-Diar-Adapt + ECAPA`** (`w=0.35`) | **`Gemma-4-12B-v1`** | Zero-token Apache-2.0 | **Maximum dual-encoder accuracy** |
| **`"best-quality"`** *(default)* | `best`, `default`, `flaxspeaker` | **`Qwen3-ForcedAligner-0.6B`** *(ON)* | **`FlaxSegment` (`whisper_tiny_enc`) + `FlaxSpeaker-XL`** | **`Gemma-4-12B-v1`** | **13.35% / 8.99%** MLS-8 | **Default zero-token single-encoder** |
| **`"balanced"`** | `ecapa-12b`, `cpu-12b` | **`Qwen3-ForcedAligner-0.6B`** *(ON)* | **`FlaxSegment` (`whisper_tiny_enc`) + `ECAPA-TDNN`** | **`Gemma-4-12B-v1`** | **19.07% / 6.22%** AMI IHM | **CPU servers (`>= 24 GiB` RAM)** |
| **`"fast"`** | `lite`, `cpu`, `e4b` | `None` *(opt-in `--word-aligner qwen3`)* | **`FlaxSegment` + `ECAPA-TDNN`** (`20.8M`) | **`Gemma-4-E4B-v2`** | **6.86% WDER** MLS-8 (GGUF) | **16 GiB laptops & Spaces (`~7.6 GiB` RAM)** |
| **`"acoustic-only"`** | `no-llm`, `realtime` | `None` *(opt-in)* | **`FlaxSegment` + `ECAPA-TDNN`** (`0.657× RT`) | `None` | **12.66% / 8.38%** MLS-8 | **Ultra-low-resource CPU (`< 2 GiB` RAM)** |
| **`"hybrid-scd"`** | `hybrid`, `powerset-scd`, `scd-fusion` | `None` | **`FlaxSegment` + `Whisper-SCD` `<st>` Fusion + `FlaxSpeaker-XL`** | **`Gemma-4-E4B-v2`** | **6.86% WDER / 40.98% cpWER** | **Acoustic+lexical `<st>` fusion + LLM** |
| **`"turn-to-diarize"`** | `t2d`, `whisper-scd`, `scd` | `None` | **`Whisper-SCD` (`small`) `<st>` + `FlaxSpeaker` + CL-Spectral** | `None` *(opt-in)* | **98.19%** MLS-8 ±500ms SCD | **Fast turn-level ASR+diarization** |
| **`"streaming"`** | `online`, `live`, `causal` | `None` | **Causal `FlaxSegment` (0-LA ONNX) + Online Centroids** | `None` | **0.345× RT** (2.9× RT CPU) | **Real-time low-latency audio streams** |

**Tips for best results:**
- **Highest accuracy on 12–16 GB consumer GPU (T4 / RTX 3060 / 4070)**: Use `profile="max", device="cuda:0", llm_backend="gguf"` (automatically offloads `12B-v1` `Q4_K_M` to GPU via `n_gpu_layers=-1`) or `llm_quantization="4bit"` with `transformers>=5.0.0`.
- **Fastest ASR**: Install `diarizers[fast-asr]` (`faster-whisper`) — `asr_backend="auto"` automatically uses CTranslate2 Whisper (`4–8×` faster on CPU & GPU).
- **Best NIST / single-speaker RTTM**: Pass `allow_overlap=False` (Python) or `--no-overlap` (CLI) to `to_rttm()` to lower NIST DER from `7.79% → 7.27%` (`10.62%` JER).
- **Best overlap-aware / Strict DER**: Keep the default `to_rttm()` (`mode="hybrid", allow_overlap=True`) — it preserves Stage 2's simultaneous overlap detection while applying `DiarizationLM` edits on acoustically ambiguous frames (`p_old - p_new <= 0.50`).
- **Missing optional aligner runtime**: If `qwen-asr` and `audiocpp_cli` are not installed, profile defaults warn and fall back cleanly to ASR timestamps; pass `word_aligner=None` / `--word-aligner none` to disable explicitly.

---

## Architecture

```text
Audio / Video (WAV / FLAC / MP3 / M4A / MP4 / OGG / OPUS / WEBM — decoded once)
  ├──> Stage 1: Multilingual ASR (diarizers.asr)
  │      └── FasterWhisperWordASR (CTranslate2) / WhisperWordASR (HF) / AudioCppASR
  │            ──> Auto language detection + Dual-track WordSegments (norm word + display_word)
  │                  │
  │                  ▼
  │    Stage 1.5: Offline Forced Alignment (diarizers.forced_alignment — ON in best-quality/max/balanced)
  │      └── Qwen3ForcedAligner / AudioCppForcedAligner (Qwen/Qwen3-ForcedAligner-0.6B)
  │            └── Auto-propagated language + Pause-aware ~30s chunks + Levenshtein DP (EN/ZH/JA/code-switching)
  │
  └──> Stage 2: Powerset Acoustic Diarization (diarizers.diarization, flaxspeaker_encoder, spectral)
         ├── FlaxSegment (Apache-2.0 zero-token 50 Hz Powerset+SCD: PyTorch / ONNX) or legacy PyanNetSegmentation
         ├── Speaker Encoder: FlaxSpeaker-XL-Diar-Adapt, ECAPA-TDNN, or Dual-Encoder Fusion
         └── powerset_ward: Ward Auto-K + Cannot-Link Cosine EM + Balanced Centering + Soft Stitching
               ──> Frame Posteriors P(t, k) (raw & smoothed) + Two-Threshold Overlap-Aware Turns
                     │
                     ▼
       Stage 3: Soft Posterior Alignment & Uncertainty (diarizers.alignment)
         ├── assign_speakers_from_probs_with_map (raw P when forced-aligned, smoothed P otherwise)
         └── compute_word_speaker_confidence (per-word acoustic confidence & Top-2 candidates)
                     │
                     ▼
       Stage 4: DiarizationLM Post-Processing & LG-TPST (diarizers.llm, diarizers.alignment)
         ├── DiarizationLM-Gemma-4-12B-v1 or E4B-v2 (CPU/CUDA GGUF, bfloat16, or 4-bit/8-bit bnb)
         └── Hungarian Chunk Reconciliation + Myers Bit-Parallel TPST + Locality-Gated TPST
                     │
                     ▼
       Stage 5: Hybrid RTTM Fusion, Adapters & Exports (diarizers.alignment, types, adapters)
         ├── fuse_frame_probs_with_llm (margin-gated Stage 2 + Stage 4 fusion, preserves overlap)
         └── DiarizedTranscript (Punctuated Text, Hybrid/Acoustic/Word RTTM, pyannote Annotation, SRT, VTT, JSON)
```

---

## Benchmark Results

**Metrics Guide** (`⬆️` higher is better, `⬇️` lower is better):
- **`Str / NIST DER (%) ⬇️`**: Continuous-time **Diarization Error Rate** (Missed Speech + False Alarm + Speaker Confusion, divided by total reference speech). **Str** (*Strict*) uses a `0.0 s` collar and scores overlapped speech; **NIST** uses a `±0.25 s` forgiveness collar around reference boundaries and excludes overlapped speech.
- **`JER (%) ⬇️`**: **Jaccard Error Rate**, average per-speaker Jaccard error (weights quiet/short speakers equally alongside dominant speakers).
- **`WER (%) ⬇️`**: Standard ASR **Word Error Rate** (ignoring speaker labels).
- **`WDER (%) ⬇️`**: **Word Diarization Error Rate** — fraction of ASR words assigned to the wrong speaker after optimal speaker mapping.
- **`cpWER (%) ⬇️`**: **Concatenated minimum-Permutation WER** — concatenates all words per speaker, computes WER per speaker, and takes the minimum over all speaker permutations (captures both ASR and speaker attribution errors jointly).
- **`SpkCntMAE` (`MAE`) ⬇️**: **Speaker Count Mean Absolute Error** — `mean(|predicted_K - reference_K|)` across recordings under automatic speaker counting (no oracle `K`).
- **`±250 ms / ±500 ms Collar F1 ⬆️`**: Event-level Speaker Change Detection (**SCD**) F1 where a predicted `<st>` boundary counts as a true positive if matched one-to-one within `±250 ms` or `±500 ms` of a reference speaker turn.
- **`Micro / Macro` Averages**: **Micro** pools all words/frames across every recording (weighted by corpus size); **Macro** averages per-corpus scores equally across corpora.
- **Runtime Metrics (`× RT`, `Peak CPU RSS`, `tok/s`)**: `× RT` = audio duration ÷ wall-clock time (higher is faster; `0.657× RT` on CPU = 1.5× real-time duration); `Peak CPU RSS ⬇️` = peak resident RAM; `tok/s ⬆️` = LLM decode throughput.

### 0. `v2.0.0` Zero-Token Apache-2.0 `FlaxSegment` & `Whisper-SCD` Blind Benchmarks

Controlled apples-to-apples segmentation comparison inside `diarizers v2.0.0` (`powerset_ward`, shared `ECAPA-TDNN` speaker encoder, automatic speaker count, zero oracle `K`):

| Segmentation Backbone (License / Runtime) | `Synth-MLS-8lang` (40 recs) Str / NIST DER ⬇️ | `AMI Test IHM` (16 mtgs) Str / NIST DER ⬇️ | `AMI Test SDM` (16 mtgs) Str / NIST DER ⬇️ | `VoxConverse Test` (232 recs) Str / NIST DER ⬇️ |
| :--- | :---: | :---: | :---: | :---: |
| *Legacy gated* `pyannote/segmentation-3.0` *(HF token)* | 18.50 / 10.23 | 19.26 / 6.49 | 22.53 / **9.05** | **13.25 / 7.63** *(MAE 1.815)* |
| **`FlaxSegment-Whisper-Tiny-Enc`** *(Apache-2.0 default, FP32)* | **12.66 / 8.38** *(0.657× RT)* | **19.07 / 6.22** | **22.31** / 9.47 *(MAE 0.438)* | 17.23 / 11.92 *(**MAE 1.780**)* |
| **`FlaxSegment-Conformer-Base-Focal-SCD`** *(Apache-2.0, from scratch)* | **12.18 / 7.62** *(MAE 0.325)* | 20.98 / 7.79 | — | — |
| **`FlaxSegment-ERes2Conformer`** *(Apache-2.0, 8.08 MB INT8 ONNX)* | 14.20 / 9.76 *(**13.83 / 9.55 INT8**)* | 20.45 / 7.63 | 25.34 / 11.13 | — |
| `FlaxSegment-Conformer-Small` *(Apache-2.0, 4.59 MB INT8 ONNX)* | 14.62 / 9.78 | 23.62 / 9.51 | 28.41 / 13.96 | — |
| `FlaxSegment-Conformer-Causal` *(Apache-2.0, 0-lookahead ONNX)* | 26.72 / 20.61 | 33.81 / 20.34 | 36.84 / 22.52 | — |

Controlled 100% Apache-2.0 end-to-end systems on all 40 unseen 8-language `Synth-MLS-8lang` conversations (shared `whisper_small_ce` ASR/SCD + `FlaxSpeaker-XL-Diar-Adapt`, automatic speaker count):

| End-to-End 100% Apache-2.0 System | WER (%) ⬇️ | WDER (%) ⬇️ | cpWER (%) ⬇️ | Strict DER (%) ⬇️ | NIST DER (%) ⬇️ | `SpkCntMAE` ⬇️ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Turn-to-Diarize` (`Whisper-SCD` `<st>` + CL-Spectral, no segmenter) | 32.96 | 18.30 | 58.78 | 33.91 | 21.20 | 0.625 |
| `Hybrid-SCD` (`FlaxSegment ERes2` + `<st>` Fusion) | 32.96 | 7.14 | 41.01 | **13.02** | **8.83** | **0.325** |
| **`Hybrid-SCD` + `DiarizationLM-Gemma-4-E4B-v2` (Q4_K_M GGUF)** | 32.96 | **6.86** | **40.98** | 13.64 | 9.31 | **0.325** |

On standalone 600-clip `Whisper-SCD` evaluation (0/600 missing-timestamp utterances), full-FT `whisper_small_scdloss` (`DEFAULT_WHISPER_SCD_MODEL`) achieves **43.80% ±250ms (+2.55 pp vs CE)** and **52.28% ±500ms (+1.02 pp vs CE)** Collar F1 on `ami_test` (while lowering AMI WER by **-8.36 pp** vs base Whisper-small) and **98.19% ±500ms Collar F1** across all 8 languages (`100.0%` on `es, fr, nl, pl`).

> **Note (`v1.4.0` Reference Tables Below):** The tables below report the verified blind held-out results from `v1.4.0` (`pyannote/segmentation-3.0` segmentation baseline) on **211 held-out test recordings** (`42.16h`, `395,782` words: `172` Fisher calls, `20` CALLHOME-English calls, `3` ICSI meetings, and `16` AMI `Mix-Headset` meetings) with automatic speaker counting (no oracle `K`) and all hyperparameters locked on a disjoint 60-recording dev set (`19.0h`).

### 1. Word-Level Diarization (`WDER`, `cpWER`, `SpkCntMAE`)

| Profile / Configuration (`bfloat16`, `LG-TPST`) | Fisher (172) WDER / cpWER (%) ⬇️ | CALLHOME (20) WDER / cpWER (%) ⬇️ | ICSI (3) WDER / cpWER (%) ⬇️ | AMI (16) WDER / cpWER (%) ⬇️ | Micro / Macro WDER (%) ⬇️ | `SpkCntMAE` ⬇️ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`acoustic-only`** (`ECAPA`, no LLM) | 4.49 / 24.58 | 6.07 / 26.81 | 7.82 / 40.14 | 9.48 / 35.68 | 5.65 / 6.96 | 0.239 |
| **`fast`** (`ECAPA` + `E4B-v2`) | 2.86 / 22.16 | 4.05 / 24.85 | 6.59 / 39.25 | 8.45 / 34.84 | 4.13 / 5.49 | 0.239 |
| `Fusion + Qwen3-Align + E4B-v2` *(4B + aligner)* | 2.60 / 21.83 | 4.11 / 24.80 | 6.04 / 38.34 | 7.29 / 33.77 | 3.71 / 5.01 | **0.174** |
| **`balanced`** (`ECAPA` + `Qwen3-Align` + `12B-v1`) | 2.44 / 21.63 | 3.81 / 24.36 | **5.59 / 37.99** | 7.23 / 33.65 | **3.54 / 4.77** | 0.239 |
| **`best-quality`** (`XL-Diar-Adapt` + `Qwen3-Align` + `12B-v1`) | 2.43 / 21.61 | **3.45 / 24.18** | 5.76 / 38.16 | 7.18 / 33.64 | **3.52 / 4.71** | 0.177 |
| **`max`** (`XL-Diar-Adapt + ECAPA` + `Qwen3-Align` + `12B-v1`) | **2.39 / 21.58** | 3.56 / 24.35 | 5.80 / 38.12 | **7.01 / 33.47** | **3.47 / 4.69** | **0.174** |

*Uses full all-speaker `cpWER` denominators (`323,413` / `18,957` / `33,255` / `88,826` words) and standard Whisper text normalization. On 10,000-resample paired cluster bootstrap (`diarizers.evaluation.evaluate_utterance`), `Qwen3-ForcedAligner-0.6B` reduces Micro WDER by `-0.29` to `-0.36 pp` (`p = 0.0000`) and Macro WDER by `-0.44` to `-0.48 pp` (`p <= 0.0010`) across all four encoder × LLM systems.*

### 2. Continuous-Time Exact `DER` & `JER`

Evaluated with `diarizers.evaluation.evaluate_der_jer` over full-recording `[0, duration]` UEMs (Macro-averaged across all 4 corpora). **Strict**: `collar=0.0, skip_overlap=False`; **NIST**: `collar=0.25s` per side (`±0.25s`), `skip_overlap=True`:

| Profile & RTTM Export Mode | Strict Macro DER (%) ⬇️ | Strict Macro JER (%) ⬇️ | NIST Macro DER (%) ⬇️ | NIST Macro JER (%) ⬇️ | Fisher (Str / NIST) ⬇️ | CALLHOME (Str / NIST) ⬇️ | ICSI (Str / NIST) ⬇️ | AMI (Str / NIST) ⬇️ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `max` — `to_rttm(mode="words", max_gap_sec=2.0, pad_sec=0.1)` | 28.89 | 32.70 | 9.88 | 14.46 | **22.3 / 4.8** | 27.2 / 9.4 | 36.2 / 12.7 | 29.9 / 12.6 |
| `acoustic-only` — `to_rttm(mode="acoustic", allow_overlap=True)` | 23.19 | 27.48 | 8.03 | 11.80 | 24.3 / 9.4 | 19.5 / 8.1 | **29.5** / 8.1 | 19.4 / 6.5 |
| `balanced` — `to_rttm(mode="hybrid", allow_overlap=True)` | 23.12 | 27.37 | 7.97 | 11.72 | 24.1 / 9.3 | 19.4 / 8.0 | **29.5** / 8.1 | 19.4 / 6.5 |
| **`best-quality`** — `to_rttm(mode="hybrid", allow_overlap=True)` *(Default)* | **22.82** | 27.13 | 7.84 | 11.50 | 24.0 / 9.2 | **18.0** / 7.5 | 29.7 / 8.2 | 19.5 / 6.4 |
| **`max`** — `to_rttm(mode="hybrid", allow_overlap=True)` | 22.85 | **26.84** | 7.79 | 11.06 | 24.0 / 9.2 | 18.4 / 7.6 | 29.6 / 8.1 | **19.3** / 6.3 |
| **`max`** — `to_rttm(mode="hybrid", allow_overlap=False)` *(Non-Overlap)* | 25.30 | 29.04 | **7.27** | **10.62** | 26.4 / 8.9 | 20.1 / **7.1** | 31.5 / **7.0** | 23.1 / **6.0** |

*Across all four encoder × LLM configurations, `Qwen3-ForcedAligner` + margin-gated Hybrid RTTM significantly beats calibrated acoustic-only Stage 2 (`mode="acoustic"`) on Strict DER (`p <= 0.0112`), Strict JER (`p <= 0.0118`), and NIST DER (`p <= 0.0054`), and reduces Strict DER by `-7.52 pp` (`30.35% → 22.85%`, `p = 0.0000`) over `v1.2.0`'s word-only `to_rttm()`.*

### 3. CPU Memory & Speed (`Q4_K_M` GGUF via `llama.cpp`, `n_ctx=6144`)

| DiarizationLM Model | `Q4_K_M` Size ⬇️ | Peak CPU RSS ⬇️ | CPU Speed (`32` threads) ⬆️ | Role |
| :--- | :---: | :---: | :---: | :--- |
| None (`acoustic-only`) | — | `< 2.0 GiB` | — | Real-time / low-RAM CPU |
| **`DiarizationLM-Gemma-4-E4B-v2`** | 5.30 GB | `7.58 GiB` | `15.4 tok/s` | `profile="fast"` (16 GiB RAM / Spaces) |
| **`DiarizationLM-Gemma-4-12B-v1`** | 7.38 GB | `14.30 GiB` | `7.5–8.0 tok/s` | `profile="best-quality"`, `"max"` & `"balanced"` |

---

## Usage Guide

### 1. Customizing Stages in Python

```python
from diarizers import (
    DiarizationLMRefiner,
    DiarizationPipeline,
    ECAPASpectralDiarizer,
    FLAXSPEAKER_XL_DIAR_PRESET,
    FasterWhisperWordASR,
    Qwen3ForcedAligner,
)

pipe = DiarizationPipeline(
    asr=FasterWhisperWordASR("openai/whisper-large-v3-turbo", device="cuda:0", language=None),
    word_aligner=Qwen3ForcedAligner(device="cuda:0", language=None),
    diarizer=ECAPASpectralDiarizer(preset=FLAXSPEAKER_XL_DIAR_PRESET, device="cuda:0"),
    llm_refiner=DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        backend="gguf",      # Auto-offloads all layers to CUDA (n_gpu_layers=-1)
        device="cuda:0",
    ),
    use_locality_gate=True,
)
result = pipe("meeting.mp4")
```

### 2. Post-Processing Any Existing Diarized Transcript

```python
from diarizers import DiarizationLMRefiner, create_diarized_text, extract_text_and_spk

hyp = "<speaker:1> hello how are you doing <speaker:2> today i am great thanks"
refiner = DiarizationLMRefiner(
    model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    backend="auto",
)
hyp_text, hyp_spk = extract_text_and_spk(hyp)
raw_tpst, lg_tpst, _ = refiner.refine_utterance(hyp_text, hyp_spk)
print(create_diarized_text(hyp_text.split(), lg_tpst.split()))
```

### 3. Evaluating `DER`, `JER`, `WER`, `WDER`, `cpWER`, and `SpkCntMAE`

```python
from diarizers import compute_corpus_metrics, evaluate_rttm_files

# Continuous-time DER & JER from RTTM files (or RTTM strings / SpeakerTurn lists via evaluate_der_jer)
strict = evaluate_rttm_files("ref.rttm", "hyp.rttm", collar_each_side=0.0, skip_overlap=False)
nist = evaluate_rttm_files("ref.rttm", "hyp.rttm", collar_each_side=0.25, skip_overlap=True)
print(f"Strict DER={strict['DER(%)']:.2f}% JER={strict['JER(%)']:.2f}%")
print(f"NIST   DER={nist['DER(%)']:.2f}% JER={nist['JER(%)']:.2f}%")

# Word-level WER, WDER, cpWER & SpkCntMAE (+ paired bootstrap CIs)
metrics = compute_corpus_metrics(utterances, hyp_spk_field="hyp_spk_llm", bootstrap_samples=1000)
```

### 4. Full CLI Reference (`diarizers` & `scripts/`)

```bash
# Inference with profile / ASR backend / language / quantization / RTTM options:
diarizers run --audio call.m4a --profile best-quality --asr-backend auto --language auto --output-rttm call.rttm
diarizers run --audio call.mp4 --profile best-quality --device cuda:0 --llm-quantization 4bit --output-srt call.srt
diarizers run --audio call.wav --profile fast --word-aligner qwen3 --no-overlap --no-punctuation

# Drop-in refinement for WhisperX JSON or pyannote/external RTTM files:
diarizers refine --whisperx-json wx.json --output-json wx_refined.json --split-segments
diarizers refine --rttm pyannote.rttm --transcript-json words.json --output-rttm out.rttm --output-srt out.srt

# Evaluation (RTTM DER/JER or JSON WDER/cpWER):
diarizers evaluate --ref-rttm ref.rttm --hyp-rttm call.rttm --collar 0.25 --skip-overlap
diarizers evaluate --input-json decoded_test.json --bootstrap-samples 1000

# Custom DiarizationLM LoRA fine-tuning & GGUF export:
diarizers prepare-sft-data --input-json train_utts.json --output-json sft.json --flavor both
diarizers train --train-json sft.json --model-name-or-path google/gemma-4-E4B --output-dir ./lora_ckpt
diarizers export --model-dir ./lora_ckpt --output-dir ./merged --base-model google/gemma-4-E4B --output-gguf model-q4_k_m.gguf
```

### 5. Interactive Demos & Notebooks

- **Google Colab T4 Quickstart**: [`examples/diarizers_colab_quickstart.ipynb`](examples/diarizers_colab_quickstart.ipynb)
- **End-to-End Audio Pipeline Space**: [`spaces/diarizers-community/diarizers`](https://huggingface.co/spaces/diarizers-community/diarizers) (or run locally via `pip install gradio && python hf_space/app.py`)
- **Text-Only DiarizationLM GGUF Space**: [`spaces/diarizers-community/DiarizationLM-GGUF`](https://huggingface.co/spaces/diarizers-community/DiarizationLM-GGUF)

---

## Pretrained Models on Hugging Face

- **DiarizationLM (Gemma 4, Multilingual, Safetensors + `Q4_K_M` GGUF, Apache-2.0)**:
  - [`diarizers-community/DiarizationLM-Gemma-4-12B-v1`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1) — Best quality (`best-quality`, `max`, `balanced`)
  - [`diarizers-community/DiarizationLM-Gemma-4-E4B-v2`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v2) — Fast CPU / 16 GiB RAM (`fast`)
- **Word-Level Forced Aligner (Apache-2.0)**:
  - [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) (`qwen-asr` PyTorch) & [`audio-cpp/audio.cpp-gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf) (`qwen3-forced-aligner-0.6b-f16.gguf` CPU)
- **Speaker Encoders (Standalone PyTorch, Apache-2.0)**:
  - [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) (`64.4M`, default in `best-quality` & `max`)
  - [`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar) (`36.3M`, compact `1.57×` faster CPU alternative)
  - [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (`20.8M`, `balanced`, `fast`, `acoustic-only` & `max` fusion)
- **Segmentation & Speaker Change Detection (Apache-2.0, Zero-Token)**:
  - [`wq2012/flaxsegment-whisper-tiny-enc-powerset`](https://huggingface.co/wq2012/flaxsegment-whisper-tiny-enc-powerset) *(default flagship, 10.03M, sweeps gated `pyannote/segmentation-3.0` 3-for-3 on MLS-8, AMI IHM & AMI SDM)*
  - [`wq2012/flaxsegment-eres2-conformer`](https://huggingface.co/wq2012/flaxsegment-eres2-conformer) *(edge INT8 ONNX flagship, 8.08 MB, 20.8× RT)*
  - [`wq2012/flaxsegment-fbank-conformer-causal`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-causal) *(0-lookahead streaming ONNX, 0.345× RT; all 8 models in [`wq2012/flaxsegment`](https://huggingface.co/collections/wq2012/flaxsegment))*
  - [`diarizers-community/whisper-small-scd`](https://huggingface.co/diarizers-community/whisper-small-scd) *(default `Whisper-SCD` full-FT `ScdLoss`, 98.19% 8-lang ±500ms SCD F1; all 5 checkpoints in [`diarizers-community/whisper-scd`](https://huggingface.co/collections/diarizers-community/whisper-scd))*
- **Legacy Segmentation (MIT, Gated HF Token, 100% Backward-Compatible)**:
  - [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0) (plus CALLHOME language-specific fine-tunes under [`diarizers-community`](https://huggingface.co/diarizers-community))

---

## Version History

| Version | Core Technical Additions | Verified Impact & Highlights |
| :--- | :--- | :--- |
| **`v2.0.0`** | **100% Apache-2.0 zero-token `FlaxSegment` backend** (`flaxsegment_backend.py`: 50 Hz / 500-frame PyTorch + ONNX support for all 6 architectures: `whisper_enc_powerset`, `eres2_conformer_seg`, `fbank_conformer_small/base/causal`, `sincnet_bilstm`) as new default; reusable PyTorch **`ScdLoss`** (`arXiv:2211.06482`, token FA/FR + N-best MWER); **`WhisperSCDASR`** (timestamp-safe `<st>` emission), **`TurnToDiarizeDiarizer`** (adjacent-turn cannot-link `SpectralClusterer`), and **`fuse_powerset_with_scd`** (`turn_to_diarize.py`); low-latency causal **`StreamingDiarizer`** (`streaming.py`); **`hybrid-scd`**, **`turn-to-diarize`** & **`streaming`** profiles; **`diarizers doctor`** CLI & `CITATION.cff`. | **Zero HF token required out of the box**; default `flaxsegment-whisper-tiny-enc-powerset` beats gated `pyannote/segmentation-3.0` 3-for-3 on Strict DER (**12.66% vs 18.50%** MLS-8, **19.07% vs 19.26%** AMI IHM, **22.31% vs 22.53%** AMI SDM); 8.08 MB INT8 `eres2` hits **13.83%** MLS-8; `Hybrid-SCD` + `DiarizationLM-E4B-v2` reaches **6.86% WDER / 40.98% cpWER**; `StreamingDiarizer` runs at **0.345× RT** (2.9× real time CPU). |
| **`v1.4.0`** | **Dual-track cased/punctuated `display_word`** (`preserve_punctuation=True`); universal zero-temp-file **`ffmpeg`/`av`/`torchaudio` media decoding** (`.mp3`/`.m4a`/`.mp4`/`.ogg`/`.opus`/`.webm`) + single-decode waveform reuse; **end-to-end multilingual auto-detection** & CJK/Japanese forced-alignment reconciliation (`100%` token match on EN, ZH, ZH+EN, JA); **`FasterWhisperWordASR`** (`faster-whisper`); drop-in **`refine_whisperx` / `refine_pyannote` / `refine_rttm`** adapters & `diarizers refine` CLI; **CUDA `n_gpu_layers=-1` GGUF offload & `4-bit`/`8-bit` `bitsandbytes`**; word-level **acoustic confidence & Top-2 candidates**; **memory-bounded long-audio windowing** & Colab T4 notebook. | **100% bit-for-bit regression parity** vs `v1.3.0` on WDER, speaker labels, and Hybrid/Non-Overlap RTTM; **`1.000` forced-align match** across EN/ZH/ZH+EN/JA (Japanese improved `0.391 → 1.000`); **`11×` lower peak segmentation memory** on 30-min audio (`41.8 MB` extra alloc). |
| **`v1.3.0`** | Offline **`Qwen3-ForcedAligner-0.6B`** (`audio.cpp` GGUF + `qwen-asr`, default ON in `best-quality`/`max`/`balanced`) with Levenshtein DP reconciliation & raw-posterior Stage 3 alignment; pure-NumPy/SciPy exact continuous-time **DER / JER** (`< 1e-7` vs `pyannote.metrics`); two-threshold overlap-aware Stage 2 decoding + **acoustic-margin-gated Hybrid RTTM** (`to_rttm`). | **Micro WDER `3.79% → 3.47%`**, **Macro WDER `5.14% → 4.69%`**, **AMI `7.92% → 7.01%`**, **ICSI `6.53% → 5.80%`**; **Strict DER `30.35% → 22.85%` (`-7.52 pp`)**, **Strict JER `33.18% → 26.84%`**, **NIST DER `11.57% → 7.79%`** (`7.27%` non-overlap). |
| **`v1.2.0`** | Diarization-trained [`FlaxSpeaker`](https://huggingface.co/collections/wq2012/flaxspeaker) `SimAM-ERes2Conformer` models (`xl_diar_adapt`, `v2_diar`, `xl_diar_pfas`) with automatic **per-segment CMVN**, **dual-encoder `XL-Diar-Adapt + ECAPA` fusion**, automatic encoder calibration (`adapt_preset_for_encoder`), and 5-tier profiles. | **Micro WDER `3.88% → 3.79%`**, **Macro WDER `5.25% → 5.14%`**, **AMI `8.11% → 7.92%`**, **`SpkCntMAE` `0.239 → 0.174` (`-27%`)**. |
| **`v1.1.0`** | Overlapping **`powerset_ward`** diarization (`pyannote/segmentation-3.0` + Ward auto-`K` + cannot-link cosine EM + balanced speaker-centroid centering + soft powerset stitching); pure-PyTorch `FlaxSpeaker` integration; multilingual **`DiarizationLM-Gemma-4-12B-v1`** & **`E4B-v2`**; configurable quality/speed profiles. | **Micro WDER `7.10% → 3.88%`**, **Macro WDER `12.67% → 5.25%`**, **ICSI `23.11% → 6.50%`**, **AMI `20.09% → 8.11%`**, **`SpkCntMAE` `1.018 → 0.239` (`-76%`)**. |
| **`v1.0.0` / `v1.0.1`** | Unified Apache-2.0 end-to-end pipeline: Whisper ASR + standalone PyTorch `pyannote/segmentation-3.0` + `ECAPA-TDNN` + Symmetric Normalized Laplacian `SpectralClusterer` + `DiarizationLM-Gemma-4-E4B-v1` (`Q4_K_M` GGUF / `bfloat16`) + Myers bit-parallel exact `TPST`, `LG-TPST`, and SFT training/export CLI. | Established reproducible open-source baseline: **Fisher `2.59%`** WDER (`LG-TPST`), **CALLHOME `4.89%`** (`Raw-TPST`), **Micro WDER `7.10%`**. |

---

## Repository Structure & Testing

```text
diarizers/
├── src/diarizers/
│   ├── __init__.py            # Public API exports
│   ├── configs.py             # PipelineProfiles, DiarizationPresets, PromptConfig
│   ├── asr.py                 # FasterWhisperWordASR, WhisperWordASR, AudioCppASR, PrecomputedASR
│   ├── forced_alignment.py    # Qwen3ForcedAligner & AudioCppForcedAligner (multilingual DP)
│   ├── diarization.py         # Universal audio I/O, FlaxSegment/PyanNet, ECAPA, powerset_ward & RTTM
│   ├── flaxsegment_backend.py # Zero-JAX PyTorch & ONNX FlaxSegment (50 Hz offline & causal models)
│   ├── flaxspeaker_encoder.py # Pure-PyTorch FlaxSpeaker SimAM-ERes2Conformer + Hybrid-PFAS
│   ├── scd_loss.py            # Apache-2.0 PyTorch ScdLoss (arXiv:2211.06482) & SCD metrics
│   ├── turn_to_diarize.py     # WhisperSCDASR, TurnToDiarizeDiarizer & Hybrid Powerset-SCD fusion
│   ├── streaming.py           # Causal StreamingDiarizer with online centroids & re-clustering
│   ├── spectral.py            # SpectralCluster v1.1 backend (vMF, VBx, hard CL, enroll, proba) + Ward/EM
│   ├── alignment.py           # Dual-track tokenizer, confidence/Top-2, Hybrid RTTM fusion, TPST/LG-TPST
│   ├── llm.py                 # DiarizationLMRefiner (CPU/CUDA GGUF & HF bfloat16/4-bit/8-bit)
│   ├── adapters.py            # Drop-in refine_whisperx, refine_pyannote & refine_rttm plugins
│   ├── pipeline.py            # DiarizersPipeline orchestrator (single-decode, auto-lang propagation)
│   ├── types.py               # WordSegment, SpeakerTurn, DiarizedTranscript (RTTM/pyannote/SRT/VTT/JSON)
│   ├── evaluation.py          # Continuous-time DER/JER, WER/WDER/cpWER/SpkCntMAE & bootstrap CIs
│   ├── dataprep.py / train.py / export.py  # SFT data prep, LoRA fine-tuning & GGUF export
│   └── cli.py                 # `diarizers` CLI entrypoint (run, refine, evaluate, prepare-data, train, export)
├── examples/                  # Ready-to-run Colab T4 GPU quickstart notebook
├── scripts/                   # Standalone inference, evaluation, dataprep, training & export scripts
├── hf_space/                  # Interactive CPU Gradio (`app.py`) & static browser (`index.html`) demos
└── tests/
    ├── test_diarizers.py      # v1.0–v1.4 unit & regression test suite
    └── test_diarizers_v2.py   # v2.0 FlaxSegment, ScdLoss, Turn-to-Diarize, Streaming & doctor tests
```

Run the linter (`flake8`) and full test suite:

```bash
bash run_tests.sh
```

---

## Citation

```bibtex
@misc{akesbi-diarizers,
  author = {Kamil Akesbi and Quan Wang and Sanchit Gandhi},
  title = {"Diarizers: A repository for speaker diarization and DiarizationLM post-processing"},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/diarizers-community/diarizers}}
}

@inproceedings{wang24h_interspeech,
  title     = {{DiarizationLM: Speaker Diarization Post-Processing with Large Language Models}},
  author    = {Quan Wang and Yiling Huang and Guanlong Zhao and Evan Clark and Wei Xia and Hank Liao},
  year      = {2024},
  booktitle = {Interspeech 2024},
  pages     = {3754--3758},
  doi       = {10.21437/Interspeech.2024-209},
}

@inproceedings{bredin-pyannote,
  author    = {Hervé Bredin},
  title     = {"pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, and recipe"},
  year      = {2023},
  booktitle = {Proc. INTERSPEECH 2023},
}

@inproceedings{xia2022turn,
  title     = {{Turn-to-Diarize}: Online Speaker Diarization Constrained by Transformer Transducer Speaker Turn Detection},
  author    = {Wei Xia and Han Lu and Quan Wang and Anshuman Tripathi and Yiling Huang and Ignacio Lopez Moreno and Hasim Sak},
  booktitle = {Proc. ICASSP 2022},
  pages     = {8077--8081},
  year      = {2022},
}

@inproceedings{zhao2023augmenting,
  title     = {Augmenting Transformer-Transducer Based Speaker Change Detection with Token-Level Training Loss},
  author    = {Guanlong Zhao and Quan Wang and Han Lu and Yiling Huang and Ignacio Lopez Moreno},
  booktitle = {Proc. ICASSP 2023},
  pages     = {1--5},
  year      = {2023},
}

@inproceedings{zhao2024usm,
  title     = {{USM-SCD}: Multilingual Speaker Change Detection Based on Large Pretrained Foundation Models},
  author    = {Guanlong Zhao and Yongqiang Wang and Jason Pelecanos and Yu Zhang and Hank Liao and Yiling Huang and Han Lu and Quan Wang},
  booktitle = {Proc. ICASSP 2024},
  pages     = {11146--11150},
  year      = {2024},
}

@article{wang2026flaxspeaker,
  title     = {{FlaxSpeaker}: An Open-Source Speaker Verification Framework in {JAX} and {Flax}},
  author    = {Quan Wang},
  journal   = {arXiv preprint arXiv:2612.45261},
  year      = {2026},
}

@inproceedings{wang2018speaker,
  title     = {Speaker Diarization with {LSTM}},
  author    = {Quan Wang and Carlton Downey and Li Wan and Philip Andrew Mansfield and Ignacio Lopez Moreno},
  booktitle = {Proc. ICASSP 2018},
  pages     = {5239--5243},
  year      = {2018},
}
```

---

## Appendix

<details>
<summary><b>Reference Comparison: DiarizationLM Models on USM + Turn-to-Diarize Frontend (211 Test Recordings)</b></summary>

| Benchmark | Test Split | WER (%) ⬇️ | Baseline WDER (%) ⬇️ | `E4B-v2` (4B) WDER (%) ⬇️ | **`12B-v1` (12B) WDER (%) ⬇️** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fisher** | 172 sessions | 15.37 | 5.32 | 3.03 | **2.89** (`17.44%` cpWER) |
| **CALLHOME** | 20 calls | 15.22 | 7.74 | 5.20 | **5.01** (`20.70%` cpWER) |
| **ICSI** | 3 meetings | 29.42 | 14.70 | 13.96 | **13.93** (`43.21%` cpWER) |
| **AMI** | 16 meetings | 24.33 | 15.68 | 14.82 | **14.44** (`39.09%` cpWER) |

</details>

<details>
<summary><b>JSON Data Format for SFT Training & Evaluation</b></summary>

All training and evaluation scripts use the standard DiarizationLM JSON format (`{"utterances": [...]}`), compatible with [`diarizationlm`](https://github.com/google/speaker-id/tree/master/DiarizationLM):

| Field | Description |
| :--- | :--- |
| `"utterance_id"` | Unique recording or session identifier string. |
| `"hyp_text"` | Space-joined sequence of normalized ASR hypothesis words. |
| `"hyp_spk"` | Space-joined sequence of 1-indexed integer speaker IDs for each word in `hyp_text`. |
| `"ref_text"` | Space-joined sequence of normalized ground-truth reference words. |
| `"ref_spk"` | Space-joined sequence of 1-indexed integer speaker IDs for each word in `ref_text`. |

</details>
