---
title: Diarizers v2.0.0 — 100% Apache-2.0 ASR, FlaxSegment & DiarizationLM
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
models:
  - wq2012/flaxsegment-whisper-tiny-enc-powerset
  - wq2012/flaxsegment-eres2-conformer
  - wq2012/flaxsegment-fbank-conformer-causal
  - diarizers-community/whisper-small-scd
  - diarizers-community/DiarizationLM-Gemma-4-12B-v1
  - diarizers-community/DiarizationLM-Gemma-4-E4B-v2
  - Qwen/Qwen3-ForcedAligner-0.6B
  - wq2012/univ_full_eres2conformer_xl_diar_adapt
  - openai/whisper-large-v3-turbo
  - speechbrain/spkrec-ecapa-voxceleb
short_description: 100% Apache-2.0 Zero-Token Diarizers v2.0.0 Audio Demo
---

# 🎙️ Diarizers (`v2.0.0`) — 100% Apache-2.0 Zero-Token ASR, FlaxSegment, Whisper-SCD, Streaming & DiarizationLM Demo

Interactive audio demo for the [`diarizers`](https://github.com/diarizers-community/diarizers) (`pip install -U "diarizers[all]"`) **`v2.0.0`** end-to-end multilingual audio pipeline — **100% Apache-2.0 with zero Hugging Face token required out of the box**!

## What's New in `v2.0.0`

- **Zero-Token Apache-2.0 `FlaxSegment` Default**: Replaces gated `pyannote/segmentation-3.0` out of the box with [`wq2012/flaxsegment-whisper-tiny-enc-powerset`](https://huggingface.co/wq2012/flaxsegment-whisper-tiny-enc-powerset) (sweeping gated pyannote 3-for-3 on blind Strict DER: `12.66%` vs `18.50%` MLS-8, `19.07%` vs `19.26%` AMI IHM, `22.31%` vs `22.53%` AMI SDM; full 8-model collection at [`wq2012/flaxsegment`](https://huggingface.co/collections/wq2012/flaxsegment)), while keeping `segmentation_model="pyannote/segmentation-3.0"` 100% backward-compatible.
- **Open `ScdLoss`, `Whisper-SCD`, `Turn-to-Diarize` & `Hybrid-SCD`**: Timestamp-safe multilingual [`diarizers-community/whisper-small-scd`](https://huggingface.co/diarizers-community/whisper-small-scd) (`0/600` missing timestamps, `98.19%` 8-language ±500 ms Collar F1; full 5-model collection at [`diarizers-community/whisper-scd`](https://huggingface.co/collections/diarizers-community/whisper-scd)) + `Hybrid-SCD` acoustic-lexical `<st>` fusion (`6.86%` WDER / `40.98%` cpWER with `DiarizationLM-Gemma-4-E4B-v2`).
- **Strictly 0-Lookahead `StreamingDiarizer`**: Causal [`wq2012/flaxsegment-fbank-conformer-causal`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-causal) ONNX running at `0.345× RT` (`2.9×` real time) on a single CPU thread at `2.0 s` latency.

## 8 Configurable Profiles (`--profile`)

- **`best-quality`** *(Default)*: `FlaxSegment` (`whisper_tiny_enc`) + [`FlaxSpeaker-XL-Diar-Adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) + [`Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) + [`DiarizationLM-Gemma-4-12B-v1`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1)
- **`max`**: Dual-encoder `FlaxSpeaker-XL-Diar-Adapt + ECAPA` fusion + `FlaxSegment` + `Qwen3-Align` + `DiarizationLM-Gemma-4-12B-v1`
- **`balanced`**: `FlaxSegment` + `ECAPA-TDNN` + `Qwen3-Align` + `DiarizationLM-Gemma-4-12B-v1`
- **`fast`**: `FlaxSegment` + `ECAPA-TDNN` + [`DiarizationLM-Gemma-4-E4B-v2`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v2) (`~7.6 GiB` RAM)
- **`acoustic-only`**: `FlaxSegment` + `ECAPA-TDNN` (`<2 GiB` RAM, no LLM)
- **`hybrid-scd`**: `FlaxSegment` + [`Whisper-SCD`](https://huggingface.co/diarizers-community/whisper-small-scd) `<st>` boundary fusion + `FlaxSpeaker-XL-Diar-Adapt` + `DiarizationLM-Gemma-4-E4B-v2`
- **`turn-to-diarize`**: `Whisper-SCD` `<st>` turn segmentation + `FlaxSpeaker-XL-Diar-Adapt` + adjacent-turn Cannot-Link `SpectralClusterer`
- **`streaming`**: Strictly 0-lookahead causal `FlaxSegment` ONNX + online `StreamingDiarizer` (`2.9×` real time CPU)

For the companion text-only multilingual `DiarizationLM` GGUF demo (`E4B-v2` & `12B-v1`), visit [`spaces/diarizers-community/DiarizationLM-GGUF`](https://huggingface.co/spaces/diarizers-community/DiarizationLM-GGUF).

## Running the Full Python Gradio App Locally

This directory includes both a zero-install browser-native static application (`index.html`) and a full Python Gradio application (`app.py`):

```bash
pip install -r requirements.txt
python app.py
```

## References

- **FlaxSegment Library**: [`github.com/wq2012/FlaxSegment`](https://github.com/wq2012/FlaxSegment) · [`pip install flaxsegment`](https://pypi.org/project/flaxsegment/)
- **DiarizationLM Paper**: [arXiv:2401.03506](https://arxiv.org/abs/2401.03506) — *DiarizationLM: Speaker Diarization Post-Processing with Large Language Models*
- **USM-SCD / ScdLoss / Turn-to-Diarize**: [arXiv:2309.08023](https://arxiv.org/abs/2309.08023), [arXiv:2211.06482](https://arxiv.org/abs/2211.06482), [arXiv:2109.11641](https://arxiv.org/abs/2109.11641)
- **FlaxSpeaker Paper**: [arXiv:2612.45261](https://arxiv.org/abs/2612.45261) — *FlaxSpeaker: An Open-Source Speaker Verification Framework in JAX and Flax*
