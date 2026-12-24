# Diarizers 1.4.0: Multilingual Forced Alignment, Overlap-Aware Hybrid RTTM, Faster-Whisper, and Drop-In WhisperX/pyannote Adapters

> `diarizers` (`v1.4.0`) is an Apache-2.0 open-source software package and end-to-end pipeline implementing and extending the algorithms described in *DiarizationLM* ([Wang et al., Interspeech 2024](https://arxiv.org/abs/2401.03506)), *Turn-to-Diarize* ([Xia et al., ICASSP 2022](https://arxiv.org/abs/2109.11641)), and *SpectralCluster* ([Wang et al., ICASSP 2018](https://arxiv.org/abs/1710.10468)).

---

## Executive Summary

When [`DiarizationLM`](https://arxiv.org/abs/2401.03506) was introduced at Interspeech 2024, it demonstrated that fine-tuned Large Language Models (LLMs) could substantially reduce Word Diarization Error Rate (WDER) on conversational speech by leveraging semantic and syntactic turn-boundary context (`"how are you"` followed by `"i am doing great"`). Over the `v1.1.0`–`v1.4.0` releases, **`diarizers`** evolved from a research baseline into a production-ready, multilingual, end-to-end speaker-attributed ASR framework:

1. **SOTA Word-Level & Continuous-Time Accuracy Across 211 Blind Test Recordings (`42.16h`, `395,782` words)**:
   - **`v1.1.0`–`v1.2.0` (`powerset_ward` + Diarization-Trained `FlaxSpeaker` + `Gemma-4-12B-v1`)**: Cut Macro WDER from `12.67% → 5.14%`, Micro WDER from `7.10% → 3.79%`, and `SpkCntMAE` from `1.018 → 0.174`.
   - **`v1.3.0` (`Qwen3-ForcedAligner-0.6B` + Overlap-Aware Hybrid RTTM + Exact `DER`/`JER`)**: Further reduced Micro WDER to **`3.47%`**, Macro WDER to **`4.69%`**, AMI to **`7.01%`**, and cut **Strict Macro DER by `-7.52 pp` (`30.35% → 22.85%`, `p = 0.0000`)** and **NIST Macro DER to `7.79%` (`7.27%` non-overlap)**.
2. **Production Usability, Speed, Multilingual & Ecosystem Adoption (`v1.4.0`)**:
   - **Dual-Track Display Text**: Preserves original capitalization and punctuation (`display_word`, `preserve_punctuation=True` by default in `to_text()`, `to_srt()`, `to_vtt()`, `to_json()`) while keeping lowercase normalized `word` sequences **100% bit-for-bit identical** for WDER, TPST, LG-TPST, and DiarizationLM prompts.
   - **Universal Audio/Video Decoding & Single-Decode Reuse**: Decodes `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.opus`, `.webm`, `.aac`, `.flac`, and `.wav` via zero-temp-file `ffmpeg` piping (`av` and `torchaudio` fallbacks), decoding file inputs only once across ASR, forced alignment, and diarization.
   - **True End-to-End Multilingual Pipeline**: Automatic language detection (`language=None` / `--language auto`) propagated directly from ASR to `Qwen3-ForcedAligner-0.6B`, script-aware CJK/SEA tokenization, and multi-character Japanese/Chinese forced-alignment expansion (`1.000` token match rate verified across EN, ZH, ZH+EN code-switching, and JA).
   - **Fast ASR & Consumer-GPU LLM Inference**: Optional `FasterWhisperWordASR` (`faster-whisper` / CTranslate2, `4–8×` faster), automatic CUDA/MPS GGUF offloading (`n_gpu_layers=-1` for `12B-v1` `Q4_K_M` on 12–16 GB GPUs such as Colab T4 / RTX 3060 / 4070), and `4-bit`/`8-bit` `bitsandbytes` HF quantization.
   - **One-Line WhisperX & pyannote.audio Adapters (`diarizers.adapters`)**: `refine_whisperx`, `refine_pyannote`, `refine_rttm`, `to_pyannote_annotation()`, and `diarizers refine` CLI bring DiarizationLM + LG-TPST to existing stacks without replacing ASR or diarization frontends.
   - **Acoustic Uncertainty & Long-Audio Memory Safety**: Per-word `acoustic_confidence` and Top-2 speaker candidates (`second_best_speaker`), ultra-short clip safety, and mini-batched powerset windowing cutting 30-minute segmentation extra allocation by **`11×`** (`41.8 MB` vs `~460 MB` naive copy).

---

## 1. Key Architectural Milestones (`v1.1.0` → `v1.4.0`)

### Stage 1 & 1.5: Fast Multilingual ASR + Offline Forced Alignment
- **Dual-Track Tokenization (`tokenize_with_display`)**: Every `WordSegment` and `DiarizedWord` carries both a normalized `word` (matching DiarizationLM training normalization) and a human-readable `display_word` (preserving capitalization, contractions, and punctuation across Latin and CJK/SEA scripts).
- **Offline `Qwen3-ForcedAligner-0.6B`**: Replaces coarse Whisper segment interpolation with exact acoustic word boundaries via pause-aware `~30s` chunking and Levenshtein DP reconciliation (`reconcile_word_timestamps`), guaranteeing 100% ASR word preservation across English, Chinese, code-switched speech, and multi-character Japanese word segmentations.

### Stage 2: Powerset Acoustic Diarization & Diarization-Trained FlaxSpeaker
- **Powerset-Masked Clean-Speaker Track Extraction**: Overlapping `10s` (`step = 2.5s`) `pyannote/segmentation-3.0` powerset posteriors isolate strictly single-speaker active frames before pooling speaker embeddings, with mini-batched slicing keeping peak RAM bounded even on multi-hour recordings.
- **Per-Segment CMVN & Dual-Encoder Fusion**: Diarization-trained `FlaxSpeaker` `SimAM-ERes2Conformer` models (`xl_diar_adapt`, `v2_diar`) use automatic per-segment CMVN (`flaxspeaker_cmvn_mode="segment"`, `ward_merge_threshold=0.75`), optionally fused with `ECAPA-TDNN` (`w=0.35`, `profile="max"`).
- **Ward Auto-`K` + Cannot-Link Cosine EM + Balanced Centroid Centering**: Prevents dominant speakers from pulling minority clusters together (`SpkCntMAE` cut from `1.018 → 0.174`).

### Stage 3–5: Soft Alignment, DiarizationLM + LG-TPST, and Hybrid RTTM
- **Soft Posterior Word Alignment + Uncertainty**: Integrates raw Stage 2 frame posteriors when forced-aligned (smoothed posteriors otherwise) and computes per-word `acoustic_confidence` and `second_best_speaker`.
- **Margin-Gated Hybrid RTTM (`fuse_frame_probs_with_llm`)**: Applies `DiarizationLM` speaker edits back into Stage 2 frame posteriors strictly on acoustically ambiguous frames (`p_old - p_new <= 0.50`), preserving high-confidence acoustic segments and simultaneous overlap while capturing LLM turn-boundary improvements (`-7.52 pp` Strict DER over word-only RTTM).

---

## 2. Verified Full-Set Benchmark Results (`211` Held-Out Test Recordings)

All benchmarks are evaluated **blind** on `172` Fisher calls, `20` CALLHOME-English calls, `3` ICSI meetings, and `16` AMI `Mix-Headset` meetings (`42.16h`, `395,782` words) with automatic speaker counting (no oracle `K`) and all hyperparameters locked on a disjoint 60-recording dev set.

### Table 1: Word-Level `WDER`, `cpWER`, and `SpkCntMAE` (`bfloat16`, `LG-TPST`)

| Profile / Configuration | Fisher (172) WDER / cpWER (%) | CALLHOME (20) WDER / cpWER (%) | ICSI (3) WDER / cpWER (%) | AMI (16) WDER / cpWER (%) | Micro / Macro WDER (%) | `SpkCntMAE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`acoustic-only`** (`ECAPA`, no LLM) | 4.49 / 24.58 | 6.07 / 26.81 | 7.82 / 40.14 | 9.48 / 35.68 | 5.65 / 6.96 | 0.239 |
| **`fast`** (`ECAPA` + `E4B-v2`) | 2.86 / 22.16 | 4.05 / 24.85 | 6.59 / 39.25 | 8.45 / 34.84 | 4.13 / 5.49 | 0.239 |
| `Fusion + Qwen3-Align + E4B-v2` *(4B + aligner)* | 2.60 / 21.83 | 4.11 / 24.80 | 6.04 / 38.34 | 7.29 / 33.77 | 3.71 / 5.01 | **0.174** |
| **`balanced`** (`ECAPA` + `Qwen3-Align` + `12B-v1`) | 2.44 / 21.63 | 3.81 / 24.36 | **5.59 / 37.99** | 7.23 / 33.65 | **3.54 / 4.77** | 0.239 |
| **`best-quality`** (`XL-Diar-Adapt` + `Qwen3-Align` + `12B-v1`) | 2.43 / 21.61 | **3.45 / 24.18** | 5.76 / 38.16 | 7.18 / 33.64 | **3.52 / 4.71** | 0.177 |
| **`max`** (`XL-Diar-Adapt + ECAPA` + `Qwen3-Align` + `12B-v1`) | **2.39 / 21.58** | 3.56 / 24.35 | 5.80 / 38.12 | **7.01 / 33.47** | **3.47 / 4.69** | **0.174** |

### Table 2: Continuous-Time Exact `DER` & `JER` (Full-Recording `[0, duration]` UEM)

| Profile & RTTM Export Mode | Strict Macro DER (%) | Strict Macro JER (%) | NIST Macro DER (`±0.25s`, skip ovl) (%) | NIST Macro JER (%) |
| :--- | :---: | :---: | :---: | :---: |
| `max` — `to_rttm(mode="words", max_gap_sec=2.0, pad_sec=0.1)` | 28.89 | 32.70 | 9.88 | 14.46 |
| `acoustic-only` — `to_rttm(mode="acoustic", allow_overlap=True)` | 23.19 | 27.48 | 8.03 | 11.80 |
| `balanced` — `to_rttm(mode="hybrid", allow_overlap=True)` | 23.12 | 27.37 | 7.97 | 11.72 |
| **`best-quality`** — `to_rttm(mode="hybrid", allow_overlap=True)` *(Default)* | **22.82** | 27.13 | 7.84 | 11.50 |
| **`max`** — `to_rttm(mode="hybrid", allow_overlap=True)` | 22.85 | **26.84** | 7.79 | 11.06 |
| **`max`** — `to_rttm(mode="hybrid", allow_overlap=False)` *(Non-Overlap)* | 25.30 | 29.04 | **7.27** | **10.62** |

### Table 3: CPU `Q4_K_M` Memory & Speed (`llama.cpp`, `n_ctx=6144`)

| Model (`Apache-2.0`) | `Q4_K_M` Size | Peak CPU RSS | CPU Speed (`32` threads) | Pipeline Profile |
| :--- | :---: | :---: | :---: | :--- |
| Acoustic Baseline (`ECAPA` `powerset_ward`) | — | `< 2.0 GiB` | — | `acoustic-only` |
| **`DiarizationLM-Gemma-4-E4B-v2`** | 5.30 GB | **`7.58 GiB`** | **`15.4 tok/s`** | `fast` |
| **`DiarizationLM-Gemma-4-12B-v1`** | 7.38 GB | **`14.30 GiB`** | `7.5–8.0 tok/s` | `best-quality`, `max`, `balanced` |

---

## 3. Quickstart & Ecosystem Adapters (`v1.4.0`)

```bash
pip install -U "diarizers[all]"
```

```python
import diarizers

# End-to-end multilingual pipeline with punctuation, forced alignment, and Hybrid RTTM
pipe = diarizers.DiarizersPipeline.from_pretrained(profile="best-quality")
result = pipe("meeting.mp4")
print(result.language, result.to_diarized_text())
print(result.to_rttm(recording_id="meeting"))

# Or drop DiarizationLM into an existing WhisperX / pyannote.audio workflow in one line:
refined_wx = diarizers.refine_whisperx(whisperx_result, split_segments_on_speaker_change=True)
refined_tr = diarizers.refine_pyannote(pyannote_annotation, whisperx_result)
```

Or via CLI:

```bash
diarizers run --audio meeting.m4a --profile best-quality --output-rttm out.rttm --output-srt out.srt
diarizers refine --whisperx-json wx.json --output-json wx_refined.json --split-segments
```

---

## 4. Interactive Demos & Colab Notebook

- **Colab T4 GPU Quickstart**: [`examples/diarizers_colab_quickstart.ipynb`](../examples/diarizers_colab_quickstart.ipynb)
- **End-to-End Audio Pipeline Space**: [`spaces/diarizers-community/diarizers`](https://huggingface.co/spaces/diarizers-community/diarizers)
- **Text-Only DiarizationLM GGUF Space**: [`spaces/diarizers-community/DiarizationLM-GGUF`](https://huggingface.co/spaces/diarizers-community/DiarizationLM-GGUF)

---

## 5. Citation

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
```
