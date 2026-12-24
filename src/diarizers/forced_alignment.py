"""Offline word-level forced alignment via Qwen3-ForcedAligner-0.6B.

Refines coarse ASR-interpolated word timestamps into exact acoustic word
boundaries while preserving 100% of the ASR transcript via Levenshtein DP
reconciliation. Supports two runtimes:

1. ``audiocpp``: Fast local CPU inference using ``audiocpp_cli`` and
   ``qwen3-forced-aligner-0.6b-f16.gguf`` (single model load per recording).
2. ``transformers``: PyTorch / Hugging Face inference via ``qwen-asr``
   (``Qwen/Qwen3-ForcedAligner-0.6B``) on GPU or CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import unicodedata
import warnings
import wave

import numpy as np

from diarizers import diarization
from diarizers import types

DEFAULT_FORCED_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_FORCED_ALIGNER_GGUF_REPO = "audio-cpp/audio.cpp-gguf"
DEFAULT_FORCED_ALIGNER_GGUF_FILE = "qwen3-forced-aligner-0.6b-f16.gguf"

_ALIGNER_SR = 16000

_ISO_TO_QWEN_LANG: Dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "yue": "Cantonese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
    "ar": "Arabic",
}

_QWEN_TO_ISO_LANG: Dict[str, str] = {
    v.lower(): k for k, v in _ISO_TO_QWEN_LANG.items()
}


def normalize_aligner_language(
    language: Optional[str],
    backend: str = "audiocpp",
) -> str:
  """Normalizes language code for either ``audiocpp`` or ``transformers``."""
  raw = (language or "en").strip()
  if not raw or raw.lower() == "auto":
    raw = "en"
  low = raw.lower()
  base_low = low.split("-")[0].split("_")[0]
  if backend == "transformers":
    if low in _ISO_TO_QWEN_LANG:
      return _ISO_TO_QWEN_LANG[low]
    if base_low in _ISO_TO_QWEN_LANG:
      return _ISO_TO_QWEN_LANG[base_low]
    if low in _QWEN_TO_ISO_LANG:
      return _ISO_TO_QWEN_LANG[_QWEN_TO_ISO_LANG[low]]
    return raw.capitalize()
  if low in _QWEN_TO_ISO_LANG:
    return _QWEN_TO_ISO_LANG[low]
  if low in _ISO_TO_QWEN_LANG:
    return low
  if base_low in _ISO_TO_QWEN_LANG:
    return base_low
  return base_low


def _norm_tok(tok: str) -> str:
  """Normalizes a word token for Levenshtein DP reconciliation."""
  return re.sub(r"[\W_]+", "", str(tok).lower(), flags=re.UNICODE)


def _write_wav_int16(path: str, wav_float: np.ndarray, sr: int = 16000) -> None:
  """Writes mono float32 audio in [-1, 1] as 16-bit PCM WAV via stdlib wave."""
  clipped = np.clip(np.asarray(wav_float, dtype=np.float32), -1.0, 1.0)
  pcm = np.round(clipped * 32767.0).astype(np.int16)
  with wave.open(path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(int(sr))
    wf.writeframes(pcm.tobytes())


def plan_alignment_chunks(
    words: Sequence[types.WordSegment],
    duration_sec: float,
    target_sec: float = 30.0,
    max_sec: float = 45.0,
    max_words: int = 140,
    pad_sec: float = 1.5,
) -> List[Dict[str, Any]]:
  """Splits words into ~30s chunks along the largest inter-word pauses."""
  n = len(words)
  dur = float(duration_sec)
  if n == 0 or dur <= 0.0:
    return []

  min_span = min(dur, 0.5)
  chunks: List[Dict[str, Any]] = []
  i = 0
  while i < n:
    t0 = float(words[i].start)
    j = i
    best_split: Optional[int] = None
    best_score = -1e9
    while j < n:
      t_end = float(words[j].end)
      span = t_end - t0
      w_cnt = j - i + 1
      if w_cnt > 1 and (span > max_sec or w_cnt > max_words):
        break
      if j + 1 < n and (
          span >= target_sec * 0.6 or w_cnt >= int(max_words * 0.6)
      ):
        gap = max(0.0, float(words[j + 1].start) - t_end)
        closeness = -abs(span - target_sec) * 0.03
        score = min(gap, 3.0) + closeness
        if score > best_score:
          best_score = score
          best_split = j + 1
      j += 1

    if j == n:
      end_idx = n
    elif best_split is not None and best_split > i:
      end_idx = best_split
    else:
      end_idx = max(i + 1, j)

    c_start = float(words[i].start)
    c_end = max(c_start, float(words[end_idx - 1].end))
    a_start = max(0.0, min(c_start - pad_sec, max(0.0, dur - min_span)))
    a_end = min(dur, max(c_end + pad_sec, a_start + min_span))
    if a_end - a_start > 58.0:
      a_end = min(dur, a_start + 58.0)
    if a_end <= a_start:
      a_start = max(0.0, dur - min_span)
      a_end = dur

    chunks.append({
        "word_start_idx": i,
        "word_end_idx": end_idx,
        "audio_start_sec": a_start,
        "audio_end_sec": a_end,
    })
    i = end_idx
  return chunks


def _slice_chunk_bounds(
    wav_len: int,
    audio_start_sec: float,
    audio_end_sec: float,
    sample_rate: int = _ALIGNER_SR,
    min_samples: int = 1600,
) -> Tuple[int, int, float, float]:
  """Computes safe non-empty sample bounds and aligned audio seconds."""
  if wav_len <= 0:
    return 0, 0, 0.0, 0.0
  eff_min = min(wav_len, max(1, int(min_samples)))
  req_s = int(round(float(audio_start_sec) * sample_rate))
  req_e = int(round(float(audio_end_sec) * sample_rate))
  s_idx = max(0, min(wav_len - eff_min, req_s))
  e_idx = max(s_idx + eff_min, min(wav_len, req_e))
  if e_idx > wav_len:
    e_idx = wav_len
    s_idx = max(0, e_idx - eff_min)
  eff_start = (
      float(audio_start_sec)
      if s_idx == req_s and 0 <= req_s < e_idx
      else float(s_idx) / float(sample_rate)
  )
  eff_end = (
      float(audio_end_sec)
      if e_idx == req_e and s_idx < req_e <= wav_len
      else float(e_idx) / float(sample_rate)
  )
  return s_idx, e_idx, eff_start, max(eff_start, eff_end)


def _extract_aligned_item(
    item: Any,
    audio_start_sec: float,
    audio_end_sec: float,
    sample_rate: int = _ALIGNER_SR,
) -> Optional[Tuple[float, float, str]]:
  """Parses a single aligner output token (dict or object) into global secs."""
  if isinstance(item, dict):
    raw_word = item.get("word")
    if raw_word is None:
      raw_word = item.get("text")
    if raw_word is None:
      return None
    w_norm = _norm_tok(raw_word)
    if not w_norm:
      return None
    if "start_sample" in item or "end_sample" in item:
      s = audio_start_sec + float(item.get("start_sample", 0)) / float(
          sample_rate
      )
      e = audio_start_sec + float(item.get("end_sample", 0)) / float(
          sample_rate
      )
    else:
      s = audio_start_sec + float(
          item.get("start_time", item.get("start", 0.0))
      )
      e = audio_start_sec + float(item.get("end_time", item.get("end", 0.0)))
  else:
    raw_word = getattr(item, "text", None)
    if raw_word is None:
      raw_word = getattr(item, "word", None)
    if raw_word is None:
      return None
    w_norm = _norm_tok(raw_word)
    if not w_norm:
      return None
    if hasattr(item, "start_sample"):
      s = audio_start_sec + float(getattr(item, "start_sample", 0)) / float(
          sample_rate
      )
      e = audio_start_sec + float(getattr(item, "end_sample", 0)) / float(
          sample_rate
      )
    else:
      s = audio_start_sec + float(
          getattr(item, "start_time", getattr(item, "start", 0.0))
      )
      e = audio_start_sec + float(
          getattr(item, "end_time", getattr(item, "end", 0.0))
      )

  s = max(audio_start_sec, min(audio_end_sec, s))
  e = max(s, min(audio_end_sec, e))
  return (s, e, w_norm)


def reconcile_word_timestamps(
    orig_words: Sequence[types.WordSegment],
    aligned_items: Sequence[Any],
    audio_start_sec: float,
    audio_end_sec: float,
    sample_rate: int = _ALIGNER_SR,
) -> Tuple[List[types.WordSegment], int]:
  """Maps aligner tokens 1-to-1 back onto ``orig_words`` via Levenshtein DP.

  Guarantees exact length and exact ``word`` string preservation with
  ``orig_words``. Unmatched tokens are smoothly interpolated between adjacent
  matched anchors (or retain their original timestamps at uncovered edges).

  Returns:
    A tuple ``(reconciled_words, num_matched)``.
  """
  n = len(orig_words)
  if n == 0:
    return [], 0

  aln_items: List[Tuple[float, float, str]] = []
  has_non_space_orig = any(
      any(types._is_cjk_or_sea_char(ch) for ch in w.word) for w in orig_words
  )
  for item in aligned_items:
    parsed = _extract_aligned_item(
        item, audio_start_sec, audio_end_sec, sample_rate=sample_rate
    )
    if parsed is None:
      continue
    s_i, e_i, tok_i = parsed
    if (
        has_non_space_orig
        and len(tok_i) > 1
        and any(types._is_cjk_or_sea_char(ch) for ch in tok_i)
    ):
      sub_parts: List[str] = []
      buf_lat: List[str] = []
      for ch in tok_i:
        if unicodedata.category(ch).startswith("M"):
          if buf_lat:
            buf_lat.append(ch)
          elif sub_parts:
            sub_parts[-1] += ch
          else:
            buf_lat.append(ch)
        elif types._is_cjk_or_sea_char(ch):
          if buf_lat:
            sub_parts.append("".join(buf_lat))
            buf_lat.clear()
          sub_parts.append(ch)
        else:
          buf_lat.append(ch)
      if buf_lat:
        sub_parts.append("".join(buf_lat))
      if len(sub_parts) > 1:
        tot_c = max(1, sum(len(sp) for sp in sub_parts))
        span_d = max(0.02, e_i - s_i)
        cur_t = s_i
        for sp in sub_parts:
          sp_d = span_d * (len(sp) / float(tot_c))
          aln_items.append((cur_t, cur_t + sp_d, sp))
          cur_t += sp_d
        continue
    aln_items.append(parsed)

  m = len(aln_items)
  orig_norms = [_norm_tok(w.word) for w in orig_words]

  if m == 0:
    fallback = [
        types.WordSegment(
            word=w.word,
            start=float(w.start),
            end=float(w.end),
            speaker=w.speaker,
            display_word=w.display_word,
            confidence=w.confidence,
        )
        for w in orig_words
    ]
    return fallback, 0

  # Fast path: exact 1-to-1 length and normalized token match.
  if m == n and all(orig_norms[k] == aln_items[k][2] for k in range(n)):
    out = [
        types.WordSegment(
            word=orig_words[k].word,
            start=round(aln_items[k][0], 4),
            end=round(max(aln_items[k][0] + 0.02, aln_items[k][1]), 4),
            speaker=orig_words[k].speaker,
            display_word=orig_words[k].display_word,
            confidence=orig_words[k].confidence,
        )
        for k in range(n)
    ]
    return out, n

  # Exact Levenshtein DP (n <= ~140, m <= ~180 -> tiny O(n * m)).
  dp = np.zeros((n + 1, m + 1), dtype=np.int32)
  for i in range(1, n + 1):
    dp[i, 0] = i
  for j in range(1, m + 1):
    dp[0, j] = j
  for i in range(1, n + 1):
    oi = orig_norms[i - 1]
    for j in range(1, m + 1):
      cost = 0 if (oi and oi == aln_items[j - 1][2]) else 1
      v_sub = dp[i - 1, j - 1] + cost
      v_del = dp[i - 1, j] + 1
      v_ins = dp[i, j - 1] + 1
      dp[i, j] = min(v_sub, v_del, v_ins)

  # Backtrace: map each original word index i -> list of aligned indices j.
  orig_to_aln: List[List[int]] = [[] for _ in range(n)]
  i, j = n, m
  while i > 0 or j > 0:
    if i > 0 and j > 0:
      oi = orig_norms[i - 1]
      aj = aln_items[j - 1][2]
      cost = 0 if (oi and oi == aj) else 1
      if dp[i, j] == dp[i - 1, j - 1] + cost:
        if cost == 0 or (oi and aj and (oi in aj or aj in oi)):
          orig_to_aln[i - 1].append(j - 1)
        i -= 1
        j -= 1
        continue
    if j > 0 and (i == 0 or dp[i, j] == dp[i, j - 1] + 1):
      # Extra aligner sub-token (e.g. "2024" -> "20", "24").
      aj = aln_items[j - 1][2]
      if i > 0 and orig_norms[i - 1] and aj in orig_norms[i - 1]:
        orig_to_aln[i - 1].append(j - 1)
      elif i < n and orig_norms[i] and aj in orig_norms[i]:
        orig_to_aln[i].append(j - 1)
      j -= 1
    else:
      i -= 1

  starts: List[Optional[float]] = [None] * n
  ends: List[Optional[float]] = [None] * n
  matched = 0
  for k in range(n):
    js = orig_to_aln[k]
    if js:
      s = min(aln_items[idx][0] for idx in js)
      e = max(aln_items[idx][1] for idx in js)
      starts[k] = s
      ends[k] = max(s + 0.02, e)
      matched += 1

  # Interpolate any unmatched words between neighboring matched anchors.
  for k in range(n):
    if starts[k] is not None:
      continue
    prev_k = next(
        (p for p in range(k - 1, -1, -1) if ends[p] is not None), None
    )
    next_k = next(
        (q for q in range(k + 1, n) if starts[q] is not None), None
    )
    if prev_k is not None and next_k is not None:
      gap_start = float(ends[prev_k])  # type: ignore[arg-type]
      gap_end = max(
          gap_start + 0.02, float(starts[next_k])  # type: ignore[arg-type]
      )
      denom = max(1, next_k - prev_k - 1)
      frac0 = (k - prev_k - 1) / float(denom)
      frac1 = (k - prev_k) / float(denom)
      s = gap_start + frac0 * (gap_end - gap_start)
      e = max(s + 0.02, gap_start + frac1 * (gap_end - gap_start))
    elif prev_k is not None:
      s = float(ends[prev_k])  # type: ignore[arg-type]
      w_k = orig_words[k]
      orig_dur = max(0.05, float(w_k.end) - float(w_k.start))
      e = min(audio_end_sec, s + orig_dur)
    elif next_k is not None:
      e = float(starts[next_k])  # type: ignore[arg-type]
      w_k = orig_words[k]
      orig_dur = max(0.05, float(w_k.end) - float(w_k.start))
      s = max(audio_start_sec, e - orig_dur)
    else:
      s = float(orig_words[k].start)
      e = max(s + 0.02, float(orig_words[k].end))
    starts[k] = s
    ends[k] = max(s + 0.02, e)

  out = [
      types.WordSegment(
          word=orig_words[k].word,
          start=round(float(starts[k]), 4),  # type: ignore[arg-type]
          end=round(float(ends[k]), 4),  # type: ignore[arg-type]
          speaker=orig_words[k].speaker,
          display_word=orig_words[k].display_word,
          confidence=orig_words[k].confidence,
      )
      for k in range(n)
  ]
  return out, matched


def _enforce_monotonic_words(
    words: List[types.WordSegment],
) -> List[types.WordSegment]:
  """Ensures non-decreasing word starts and positive durations."""
  if not words:
    return []
  out = [
      types.WordSegment(
          word=words[0].word,
          start=float(words[0].start),
          end=max(float(words[0].start) + 0.02, float(words[0].end)),
          speaker=words[0].speaker,
          display_word=words[0].display_word,
          confidence=words[0].confidence,
      )
  ]
  for w in words[1:]:
    s = max(float(w.start), out[-1].start)
    e = float(w.end)
    if e < s + 0.01:
      e = round(s + 0.02, 4)
    out.append(
        types.WordSegment(
            word=w.word,
            start=s,
            end=e,
            speaker=w.speaker,
            display_word=w.display_word,
            confidence=w.confidence,
        )
    )
  return out


def _apply_transformers_v5_compat_shim() -> None:
  """Applies lightweight compatibility shims for ``qwen-asr``."""
  try:
    from transformers.utils import generic as tf_generic

    if not hasattr(tf_generic, "check_model_inputs"):
      def _noop_check_model_inputs(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
          return args[0]

        def _decorator(fn: Any) -> Any:
          return fn

        return _decorator

      tf_generic.check_model_inputs = _noop_check_model_inputs  # type: ignore
  except Exception:
    pass

  try:
    import torch
    from transformers import modeling_rope_utils

    rope_fns = getattr(modeling_rope_utils, "ROPE_INIT_FUNCTIONS", None)
    if isinstance(rope_fns, dict) and "default" not in rope_fns:
      def _default_rope_init(
          config: Any,
          device: Any = None,
          seq_len: Any = None,
          **kwargs: Any,
      ) -> Tuple[Any, float]:
        del seq_len, kwargs
        base = float(getattr(config, "rope_theta", 10000.0))
        partial = float(getattr(config, "partial_rotary_factor", 1.0))
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
          head_dim = int(config.hidden_size) // int(
              config.num_attention_heads
          )
        dim = int(head_dim * partial)
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device=device, dtype=torch.float
                )
                / dim
            )
        )
        return inv_freq, 1.0

      rope_fns["default"] = _default_rope_init
  except Exception:
    pass


def _parse_audiocpp_stdout(stdout: str) -> Dict[int, List[Dict[str, Any]]]:
  """Parses ``request_index=...`` and ``word_timestamps=[...]`` from stdout."""
  parsed: Dict[int, List[Dict[str, Any]]] = {}
  cur_idx: Optional[int] = None
  for line in stdout.splitlines():
    if line.startswith("request_index="):
      try:
        cur_idx = int(line.split("=", 1)[1].strip())
      except ValueError:
        cur_idx = None
    elif line.startswith("word_timestamps=") and cur_idx is not None:
      raw_json = line.split("=", 1)[1].strip()
      try:
        obj = json.loads(raw_json)
        parsed[cur_idx] = obj if isinstance(obj, list) else []
      except json.JSONDecodeError:
        parsed[cur_idx] = []
  return parsed


class Qwen3ForcedAligner:
  """Offline word-level forced aligner powered by Qwen3-ForcedAligner-0.6B.

  Initialization is strictly lazy (zero model download or runtime import until
  called). When ``strict=False`` (default when inherited from a pipeline
  profile) and neither ``qwen-asr`` nor ``audiocpp_cli`` is available, emits a
  ``RuntimeWarning`` and returns the input ASR ``WordSegment`` list unchanged.
  """

  accepts_waveform_array: bool = True

  def __init__(
      self,
      model_name_or_path: str = DEFAULT_FORCED_ALIGNER_MODEL,
      backend: str = "auto",
      device: str = "cpu",
      language: Optional[str] = "en",
      gguf_path: Optional[str] = None,
      audiocpp_cli_path: Optional[str] = None,
      threads: int = 8,
      batch_size: int = 1,
      target_chunk_sec: float = 30.0,
      max_chunk_sec: float = 45.0,
      max_words_per_chunk: int = 140,
      pad_sec: float = 1.5,
      strict: bool = False,
  ):
    self.model_name_or_path = model_name_or_path
    self.backend = backend.strip().lower()
    if self.backend not in ("auto", "audiocpp", "transformers"):
      raise ValueError(
          f"Unknown word aligner backend '{backend}'. "
          "Choose 'auto', 'audiocpp', or 'transformers'."
      )
    self.device = device
    self.language = language
    self.gguf_path = gguf_path
    self.audiocpp_cli_path = audiocpp_cli_path
    self.threads = max(1, int(threads))
    self.batch_size = max(1, int(batch_size))
    self.target_chunk_sec = float(target_chunk_sec)
    self.max_chunk_sec = float(max_chunk_sec)
    self.max_words_per_chunk = max(10, int(max_words_per_chunk))
    self.pad_sec = max(0.0, float(pad_sec))
    self.strict = bool(strict)

    self._resolved_backend: Optional[str] = None
    self._resolved_cli: Optional[str] = None
    self._resolved_gguf: Optional[str] = None
    self._tf_model: Any = None
    self.last_alignment_applied: bool = False
    self.last_matched_fraction: float = 0.0

  def _find_audiocpp_cli(self) -> Optional[str]:
    if self.audiocpp_cli_path:
      if os.path.isfile(self.audiocpp_cli_path):
        return self.audiocpp_cli_path
      found = shutil.which(self.audiocpp_cli_path)
      if found:
        return found
      return None
    env_cli = os.environ.get("DIARIZERS_AUDIOCPP_CLI", "").strip()
    if env_cli and os.path.isfile(env_cli):
      return env_cli
    return shutil.which("audiocpp_cli")

  def _resolve_gguf_path(self) -> str:
    if self._resolved_gguf and os.path.isfile(self._resolved_gguf):
      return self._resolved_gguf
    candidates = [
        self.gguf_path,
        self.model_name_or_path
        if str(self.model_name_or_path).endswith(".gguf")
        else None,
        os.environ.get("DIARIZERS_ALIGNER_GGUF"),
        os.path.join(
            os.environ.get("DIARIZERS_MODEL_DIR", "/tmp/diarizers_models"),
            DEFAULT_FORCED_ALIGNER_GGUF_FILE,
        ),
    ]
    for cand in candidates:
      if cand and os.path.isfile(cand):
        self._resolved_gguf = cand
        return cand

    from huggingface_hub import hf_hub_download

    repo_id = DEFAULT_FORCED_ALIGNER_GGUF_REPO
    filename = DEFAULT_FORCED_ALIGNER_GGUF_FILE
    if (
        "/" in self.model_name_or_path
        and "gguf" in self.model_name_or_path.lower()
    ):
      repo_id = self.model_name_or_path
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    self._resolved_gguf = str(downloaded)
    return self._resolved_gguf

  def _has_qwen_asr(self) -> bool:
    try:
      _apply_transformers_v5_compat_shim()
      import importlib.util

      return importlib.util.find_spec("qwen_asr") is not None
    except Exception:
      return False

  def _resolve_backend(self) -> Optional[str]:
    if self._resolved_backend is not None:
      return self._resolved_backend

    cli_path = self._find_audiocpp_cli()
    has_qwen = self._has_qwen_asr()
    wants_cuda = str(self.device).startswith("cuda")

    if self.backend == "audiocpp":
      if cli_path:
        self._resolved_cli = cli_path
        self._resolved_backend = "audiocpp"
        return "audiocpp"
      return None

    if self.backend == "transformers":
      if has_qwen:
        self._resolved_backend = "transformers"
        return "transformers"
      return None

    # backend == "auto"
    if wants_cuda:
      if has_qwen:
        self._resolved_backend = "transformers"
        return "transformers"
      if cli_path:
        self._resolved_cli = cli_path
        self._resolved_backend = "audiocpp"
        return "audiocpp"
      return None

    # CPU / default: prefer audiocpp when installed, else transformers.
    if cli_path:
      self._resolved_cli = cli_path
      self._resolved_backend = "audiocpp"
      return "audiocpp"
    if has_qwen:
      self._resolved_backend = "transformers"
      return "transformers"
    return None

  def _ensure_transformers_model(self) -> Any:
    if self._tf_model is not None:
      return self._tf_model
    _apply_transformers_v5_compat_shim()
    import torch
    from qwen_asr import Qwen3ForcedAligner as HFQwen3ForcedAligner

    use_cuda = (
        str(self.device).startswith("cuda") and torch.cuda.is_available()
    )
    dtype = torch.bfloat16 if use_cuda else torch.float32
    device_map = self.device if use_cuda else "cpu"
    self._tf_model = HFQwen3ForcedAligner.from_pretrained(
        self.model_name_or_path,
        dtype=dtype,
        device_map=device_map,
    )
    return self._tf_model

  def _align_chunks_audiocpp(
      self,
      wav: np.ndarray,
      words: Sequence[types.WordSegment],
      chunks: List[Dict[str, Any]],
      language: Optional[str] = None,
  ) -> Tuple[List[types.WordSegment], int]:
    cli_path = self._resolved_cli or self._find_audiocpp_cli()
    if not cli_path:
      raise RuntimeError("audiocpp_cli executable not found.")
    gguf_path = self._resolve_gguf_path()
    eff_lang = language if language is not None else self.language
    lang_code = normalize_aligner_language(eff_lang, backend="audiocpp")

    if len(wav) == 0:
      return list(words), 0

    aligned_all: List[types.WordSegment] = []
    total_matched = 0
    with tempfile.TemporaryDirectory(prefix="diarizers_q3a_") as tmpdir:
      req_list: List[Dict[str, Any]] = []
      eff_bounds: List[Tuple[float, float]] = []
      for ci, ch in enumerate(chunks):
        s_idx, e_idx, eff_s, eff_e = _slice_chunk_bounds(
            len(wav), ch["audio_start_sec"], ch["audio_end_sec"]
        )
        eff_bounds.append((eff_s, eff_e))
        c_wav_path = os.path.join(tmpdir, f"chunk_{ci:04d}.wav")
        _write_wav_int16(c_wav_path, wav[s_idx:e_idx], sr=_ALIGNER_SR)
        c_words = words[ch["word_start_idx"]:ch["word_end_idx"]]
        req_list.append({
            "audio": c_wav_path,
            "language": lang_code,
            "text": types.join_display_words([w.word for w in c_words]),
        })

      seq_path = os.path.join(tmpdir, "requests.json")
      with open(seq_path, "w", encoding="utf-8") as f:
        json.dump(req_list, f)

      cmd = [
          cli_path,
          "--task",
          "align",
          "--family",
          "qwen3_forced_aligner",
          "--model",
          gguf_path,
          "--backend",
          "cpu",
          "--threads",
          str(self.threads),
          "--request-sequence",
          seq_path,
      ]
      proc = subprocess.run(cmd, capture_output=True, text=True)
      if proc.returncode != 0:
        raise RuntimeError(
            f"audiocpp_cli forced alignment failed (rc={proc.returncode}): "
            f"{proc.stderr[-500:]}"
        )
      parsed_by_idx = _parse_audiocpp_stdout(proc.stdout)

      for ci, ch in enumerate(chunks):
        c_words = words[ch["word_start_idx"]:ch["word_end_idx"]]
        aln_raw = parsed_by_idx.get(ci, [])
        eff_s, eff_e = eff_bounds[ci]
        rec_words, n_m = reconcile_word_timestamps(
            c_words,
            aln_raw,
            audio_start_sec=eff_s,
            audio_end_sec=eff_e,
            sample_rate=_ALIGNER_SR,
        )
        aligned_all.extend(rec_words)
        total_matched += n_m

    return _enforce_monotonic_words(aligned_all), total_matched

  def _align_chunks_transformers(
      self,
      wav: np.ndarray,
      words: Sequence[types.WordSegment],
      chunks: List[Dict[str, Any]],
      language: Optional[str] = None,
  ) -> Tuple[List[types.WordSegment], int]:
    if len(wav) == 0:
      return list(words), 0
    model = self._ensure_transformers_model()
    eff_lang = language if language is not None else self.language
    lang_name = normalize_aligner_language(
        eff_lang, backend="transformers"
    )
    aligned_all: List[types.WordSegment] = []
    total_matched = 0

    for b_start in range(0, len(chunks), self.batch_size):
      batch = chunks[b_start:b_start + self.batch_size]
      audios: List[Tuple[np.ndarray, int]] = []
      texts: List[str] = []
      langs: List[str] = []
      eff_bounds: List[Tuple[float, float]] = []
      for ch in batch:
        s_idx, e_idx, eff_s, eff_e = _slice_chunk_bounds(
            len(wav), ch["audio_start_sec"], ch["audio_end_sec"]
        )
        eff_bounds.append((eff_s, eff_e))
        audios.append((wav[s_idx:e_idx].astype(np.float32, copy=False), 16000))
        c_words = words[ch["word_start_idx"]:ch["word_end_idx"]]
        texts.append(types.join_display_words([w.word for w in c_words]))
        langs.append(lang_name)

      raw_results = model.align(audio=audios, text=texts, language=langs)
      if len(batch) == 1 and raw_results and not isinstance(
          raw_results[0], (list, tuple)
      ):
        raw_results = [raw_results]

      for ci, ch in enumerate(batch):
        c_words = words[ch["word_start_idx"]:ch["word_end_idx"]]
        aln_items = raw_results[ci] if ci < len(raw_results) else []
        eff_s, eff_e = eff_bounds[ci]
        rec_words, n_m = reconcile_word_timestamps(
            c_words,
            aln_items,
            audio_start_sec=eff_s,
            audio_end_sec=eff_e,
            sample_rate=_ALIGNER_SR,
        )
        aligned_all.extend(rec_words)
        total_matched += n_m

    return _enforce_monotonic_words(aligned_all), total_matched

  def __call__(
      self,
      audio_input: Union[str, os.PathLike, np.ndarray, Tuple[np.ndarray, int]],
      words: Sequence[types.WordSegment],
      language: Optional[str] = None,
  ) -> List[types.WordSegment]:
    """Refines ``words`` timestamps against ``audio_input``."""
    self.last_alignment_applied = False
    self.last_matched_fraction = 0.0
    if not words:
      return []

    backend = self._resolve_backend()
    if backend is None:
      msg = (
          f"Word aligner '{self.model_name_or_path}' requested, but neither "
          "'qwen-asr' nor 'audiocpp_cli' is installed. Install via "
          '`pip install "diarizers[align]"` (or install audio.cpp / set '
          "DIARIZERS_AUDIOCPP_CLI), or pass word_aligner=None to disable."
      )
      if self.strict:
        raise ImportError(msg)
      warnings.warn(
          f"{msg} Falling back to ASR timestamps.",
          RuntimeWarning,
          stacklevel=2,
      )
      return list(words)

    wav = diarization.load_audio_16k(audio_input, target_sr=_ALIGNER_SR)
    if wav.size == 0:
      return list(words)
    dur_sec = float(len(wav)) / float(_ALIGNER_SR)
    chunks = plan_alignment_chunks(
        words,
        duration_sec=dur_sec,
        target_sec=self.target_chunk_sec,
        max_sec=self.max_chunk_sec,
        max_words=self.max_words_per_chunk,
        pad_sec=self.pad_sec,
    )
    if not chunks:
      return list(words)

    eff_lang = language if language is not None else self.language
    if backend == "audiocpp":
      aligned, n_matched = self._align_chunks_audiocpp(
          wav, words, chunks, language=eff_lang
      )
    else:
      aligned, n_matched = self._align_chunks_transformers(
          wav, words, chunks, language=eff_lang
      )

    self.last_alignment_applied = n_matched > 0
    self.last_matched_fraction = float(n_matched) / float(max(1, len(words)))
    return aligned


class AudioCppForcedAligner(Qwen3ForcedAligner):
  """CPU forced aligner pre-configured for ``audiocpp_cli`` + GGUF."""

  def __init__(
      self,
      gguf_path: Optional[str] = None,
      audiocpp_cli_path: Optional[str] = None,
      language: str = "en",
      threads: int = 8,
      strict: bool = False,
      **kwargs: Any,
  ):
    super().__init__(
        model_name_or_path=gguf_path or DEFAULT_FORCED_ALIGNER_GGUF_REPO,
        backend="audiocpp",
        device="cpu",
        language=language,
        gguf_path=gguf_path,
        audiocpp_cli_path=audiocpp_cli_path,
        threads=threads,
        strict=strict,
        **kwargs,
    )
