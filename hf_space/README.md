---
title: Diarizers v1.4.0 — Open-Source ASR, Forced Alignment & DiarizationLM
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
models:
  - diarizers-community/DiarizationLM-Gemma-4-12B-v1
  - diarizers-community/DiarizationLM-Gemma-4-E4B-v2
  - Qwen/Qwen3-ForcedAligner-0.6B
  - wq2012/univ_full_eres2conformer_xl_diar_adapt
  - wq2012/univ_full_eres2conformer_v2_diar
  - openai/whisper-large-v3-turbo
  - pyannote/segmentation-3.0
  - speechbrain/spkrec-ecapa-voxceleb
short_description: ASR, Forced Alignment, Diarization & DiarizationLM Demo
---

# 🎙️ Diarizers (`v1.4.0`) — End-to-End Open-Source ASR, Forced Alignment, Speaker Diarization & DiarizationLM Demo

Interactive audio demo for the [`diarizers`](https://github.com/diarizers-community/diarizers) (`pip install -U "diarizers[all]"`) `v1.4.0` end-to-end multilingual audio pipeline, featuring **dual-track cased/punctuated transcripts**, universal `.mp3`/`.m4a`/`.mp4`/`.webm` decoding, **`FasterWhisperWordASR`**, automatic language propagation into **`Qwen3-ForcedAligner-0.6B`**, **drop-in `refine_whisperx` / `refine_pyannote` adapters**, **Overlap-Aware Hybrid RTTM (`-7.52 pp` Strict DER)**, exact continuous-time **DER / JER** evaluation, and five configurable **Quality vs. Speed Profiles**:

- **`max`**: `openai/whisper-large-v3-turbo` + [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) + [`FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker) [`univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) + `ECAPA-TDNN` dual-encoder fusion (`powerset_ward`) + [`DiarizationLM-Gemma-4-12B-v1`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1) (**`3.47%` micro / `4.69%` macro WDER**, **`22.85%` Strict / `7.79%` NIST DER**, `7.01%` AMI, `0.174` `SpkCntMAE` across 211 held-out benchmark recordings)
- **`best-quality`** *(Default)*: `openai/whisper-large-v3-turbo` + [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) + [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) (`powerset_ward`, segment-CMVN) + [`DiarizationLM-Gemma-4-12B-v1`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1) (**`3.52%` micro / `4.71%` macro WDER**, **`22.82%` Strict / `7.84%` NIST DER**, `0.177` `SpkCntMAE`)
- **`balanced`**: `openai/whisper-large-v3-turbo` + [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) + `ECAPA-TDNN` (`powerset_ward`, `15×` faster CPU encoder) + [`DiarizationLM-Gemma-4-12B-v1`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-12B-v1) (**`3.54%` micro / `4.77%` macro WDER**, **`23.12%` Strict / `7.97%` NIST DER**)
- **`fast`**: `openai/whisper-large-v3-turbo` + `ECAPA-TDNN` (`powerset_ward`) + [`DiarizationLM-Gemma-4-E4B-v2`](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v2) (`4.13%` micro WDER, `2×` faster CPU generation, `~7.6 GiB` RAM)
- **`acoustic-only`**: `openai/whisper-large-v3-turbo` + `ECAPA-TDNN` (`powerset_ward`, `5.65%` micro WDER, **`23.19%` Strict / `8.03%` NIST DER**, `<2 GiB` RAM, no LLM)

For the companion text-only multilingual `DiarizationLM` GGUF demo (`E4B-v2` & `12B-v1`), visit [`spaces/diarizers-community/DiarizationLM-GGUF`](https://huggingface.co/spaces/diarizers-community/DiarizationLM-GGUF).

## Running the Full Python Gradio App Locally

This directory includes both a zero-install browser-native static application (`index.html`) and a full Python Gradio application (`app.py`):

```bash
pip install -r requirements.txt
python app.py
```
