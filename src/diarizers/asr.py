"""Open-source Apache-2.0 ASR backends with word-level timestamps."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
  import soundfile as sf
except ImportError:  # pragma: no cover
  sf = None  # type: ignore

try:
  import torch
except ImportError:  # pragma: no cover
  torch = None  # type: ignore

from diarizers import alignment
from diarizers import diarization
from diarizers import types

_WHISPER_LANG_TOKEN_RE = re.compile(r"<\|([a-z]{2,3})\|>")
_WHISPER_NON_LANG_TOKENS = frozenset({
    "sot",
    "eot",
    "not",
    "sol",
    "eol",
    "pad",
    "eos",
    "bos",
    "unk",
})

_FASTER_WHISPER_ALIASES: Dict[str, str] = {
    "openai/whisper-tiny": "tiny",
    "openai/whisper-tiny.en": "tiny.en",
    "openai/whisper-base": "base",
    "openai/whisper-base.en": "base.en",
    "openai/whisper-small": "small",
    "openai/whisper-small.en": "small.en",
    "openai/whisper-medium": "medium",
    "openai/whisper-medium.en": "medium.en",
    "openai/whisper-large-v1": "large-v1",
    "openai/whisper-large-v2": "large-v2",
    "openai/whisper-large-v3": "large-v3",
    "openai/whisper-large-v3-turbo": "turbo",
    "distil-whisper/distil-large-v3": "distil-large-v3",
    "distil-whisper/distil-large-v2": "distil-large-v2",
    "distil-whisper/distil-medium.en": "distil-medium.en",
    "distil-whisper/distil-small.en": "distil-small.en",
}


def resolve_faster_whisper_model(model_name_or_path: str) -> str:
  """Maps common HF Whisper repo IDs to faster-whisper CTranslate2 names."""
  clean = str(model_name_or_path).strip()
  if os.path.exists(clean):
    return clean
  return _FASTER_WHISPER_ALIASES.get(clean, clean)


def _normalize_language_arg(language: Optional[str]) -> Optional[str]:
  """Normalizes language argument ('auto'/''/None -> None for auto-detect)."""
  if language is None:
    return None
  clean = str(language).strip().lower()
  if not clean or clean in ("auto", "none", "detect"):
    return None
  return clean.split("-")[0].split("_")[0]


def _extract_whisper_language_token(raw_decoded: str) -> Optional[str]:
  """Extracts Whisper predicted ISO language token (e.g. ``<|zh|>``)."""
  for match in _WHISPER_LANG_TOKEN_RE.finditer(raw_decoded):
    code = match.group(1).lower()
    if code not in _WHISPER_NON_LANG_TOKENS:
      return code
  return None


def _deduplicate_repetitions(
    words: List[str],
    max_ngram: int = 6,
    max_repeats: int = 4,
) -> List[str]:
  """Collapses consecutive repeated n-grams from ASR hallucination loops."""
  if len(words) <= max_repeats:
    return words
  out = list(words)
  for n in range(1, max_ngram + 1):
    cleaned: List[str] = []
    i = 0
    while i < len(out):
      cleaned.append(out[i])
      if len(cleaned) >= n * (max_repeats + 1):
        tail = cleaned[-n:]
        is_rep = all(
            cleaned[-n * (r + 1):-n * r] == tail
            for r in range(1, max_repeats + 1)
        )
        if is_rep:
          del cleaned[-n:]
      i += 1
    out = cleaned
  return out


def _deduplicate_word_pairs(
    pairs: List[Tuple[str, str]],
    max_ngram: int = 6,
    max_repeats: int = 4,
) -> List[Tuple[str, str]]:
  """Deduplicates ``(norm, display)`` pairs keyed by normalized token."""
  if len(pairs) <= max_repeats:
    return pairs
  out = list(pairs)
  for n in range(1, max_ngram + 1):
    cleaned: List[Tuple[str, str]] = []
    i = 0
    while i < len(out):
      cleaned.append(out[i])
      if len(cleaned) >= n * (max_repeats + 1):
        tail = [p[0] for p in cleaned[-n:]]
        is_rep = all(
            [p[0] for p in cleaned[-n * (r + 1):-n * r]] == tail
            for r in range(1, max_repeats + 1)
        )
        if is_rep:
          del cleaned[-n:]
      i += 1
    out = cleaned
  return out


def _opt_str(val: Any) -> str:
  """Converts a value to str, treating None as empty string."""
  return "" if val is None else str(val)


def _opt_float(val: Any) -> Optional[float]:
  """Converts a value to a finite float, or returns None."""
  if val is None:
    return None
  try:
    f = float(val)
  except (TypeError, ValueError):
    return None
  return f if math.isfinite(f) else None


def _select_language_probe_chunks(
    chunks: List[np.ndarray],
    max_probes: int = 3,
) -> Tuple[List[int], List[float]]:
  """Selects up to ``max_probes`` speech-active chunk indices and chunk RMS."""
  if not chunks:
    return [], []
  rms_vals = [
      float(np.sqrt(np.mean(np.square(c, dtype=np.float32))))
      if c.size > 0
      else 0.0
      for c in chunks
  ]
  if len(chunks) == 1:
    return [0], rms_vals
  max_rms = max(rms_vals)
  if max_rms <= 1e-8:
    return [0], rms_vals
  thresh = 0.20 * max_rms
  active = [i for i, r in enumerate(rms_vals) if r >= thresh]
  if not active:
    active = [int(np.argmax(rms_vals))]
  if len(active) <= max_probes:
    return active, rms_vals
  step = (len(active) - 1) / float(max_probes - 1)
  chosen: List[int] = []
  for k in range(max_probes):
    idx = active[int(round(k * step))]
    if idx not in chosen:
      chosen.append(idx)
  return chosen, rms_vals


def _resolve_word_dict_bounds(
    items: Sequence[Dict[str, Any]],
    default_start: Optional[float] = None,
    default_end: Optional[float] = None,
) -> List[Tuple[float, float]]:
  """Resolves (start, end) bounds for word dicts, interpolating None gaps."""
  n = len(items)
  raw_s: List[Optional[float]] = [
      _opt_float(w.get("start")) for w in items
  ]
  raw_e: List[Optional[float]] = [
      _opt_float(w.get("end")) for w in items
  ]
  for i in range(n):
    if raw_s[i] is not None and raw_e[i] is None:
      raw_e[i] = raw_s[i] + 0.05
    elif raw_e[i] is not None and raw_s[i] is None:
      raw_s[i] = max(0.0, raw_e[i] - 0.05)

  bounds: List[Tuple[float, float]] = [(0.0, 0.05)] * n
  i = 0
  while i < n:
    if raw_s[i] is not None and raw_e[i] is not None:
      s_val = float(raw_s[i])
      e_val = max(s_val, float(raw_e[i]))
      bounds[i] = (s_val, e_val)
      i += 1
      continue
    j = i
    while j < n and (raw_s[j] is None or raw_e[j] is None):
      j += 1
    prev_e = bounds[i - 1][1] if i > 0 else default_start
    next_s = raw_s[j] if j < n else default_end
    cnt = j - i
    if prev_e is not None and next_s is not None and next_s >= prev_e:
      span = max(0.02 * cnt, float(next_s) - float(prev_e))
      step = span / float(cnt)
      for k in range(cnt):
        cs = float(prev_e) + k * step
        bounds[i + k] = (cs, cs + step)
    elif prev_e is not None:
      for k in range(cnt):
        cs = float(prev_e) + k * 0.05
        bounds[i + k] = (cs, cs + 0.05)
    elif next_s is not None:
      base_s = max(0.0, float(next_s) - cnt * 0.05)
      step = max(0.02, (float(next_s) - base_s) / float(cnt))
      for k in range(cnt):
        cs = base_s + k * step
        bounds[i + k] = (cs, cs + step)
    else:
      for k in range(cnt):
        cs = k * 0.05
        bounds[i + k] = (cs, cs + 0.05)
    i = j
  return bounds


def word_dicts_to_word_segments(
    word_dicts: Sequence[Dict[str, Any]],
    default_start: Optional[float] = None,
    default_end: Optional[float] = None,
    default_speaker: Optional[Any] = None,
) -> List[types.WordSegment]:
  """Converts word dictionaries into normalized single-token WordSegments."""
  items = [w for w in word_dicts if _opt_str(w.get("word")).strip()]
  if not items:
    return []
  bounds = _resolve_word_dict_bounds(
      items, default_start=default_start, default_end=default_end
  )
  out: List[types.WordSegment] = []
  pbuf = alignment._PunctuationBuffer()
  for w, (ws, we) in zip(items, bounds):
    raw_w = _opt_str(w.get("word")).strip()
    if not raw_w:
      continue
    pairs = alignment.tokenize_with_display(raw_w)
    if not pairs:
      suffix = pbuf.feed(raw_w, has_prev=bool(out), spaced=True)
      if suffix is not None and out:
        out[-1].display_word = out[-1].display_text + suffix
      continue
    spk = w.get("speaker")
    if spk is None or str(spk).strip() == "":
      spk = default_speaker
    spk_str = str(spk).strip() if spk is not None else None
    if spk_str == "":
      spk_str = None
    conf_val = _opt_float(w.get("confidence", w.get("score")))
    explicit_disp = w.get("display_word")
    prefix = pbuf.consume_prefix()
    pbuf.observe_token(raw_w)
    if len(pairs) == 1:
      nw, dw = pairs[0]
      base_disp = str(explicit_disp) if explicit_disp else dw
      final_disp = (
          prefix + base_disp
          if prefix and not base_disp.startswith(prefix)
          else base_disp
      )
      out.append(
          types.WordSegment(
              word=nw,
              start=ws,
              end=max(ws, we),
              speaker=spk_str,
              display_word=final_disp,
              confidence=conf_val,
          )
      )
    else:
      tot_c = max(1, sum(len(nw) for nw, _ in pairs))
      dur = max(0.02, we - ws)
      cur = ws
      for idx_p, (nw, dw) in enumerate(pairs):
        wd = dur * (len(nw) / float(tot_c))
        d_out = prefix + dw if (idx_p == 0 and prefix) else dw
        out.append(
            types.WordSegment(
                word=nw,
                start=cur,
                end=cur + wd,
                speaker=spk_str,
                display_word=d_out,
                confidence=conf_val,
            )
        )
        cur += wd
  leftover = pbuf.consume_prefix()
  if leftover and out:
    out[-1].display_word = out[-1].display_text + leftover
  return out


def turns_to_word_segments(
    turns: Sequence[Dict[str, Any]],
    default_start: float = 0.0,
) -> List[types.WordSegment]:
  """Interpolates word-level timestamps from turn-level transcripts."""
  words_out: List[types.WordSegment] = []
  for turn in turns:
    raw_txt = turn.get("transcript")
    if raw_txt is None:
      raw_txt = turn.get("text")
    txt = _opt_str(raw_txt)
    pairs = alignment.tokenize_with_display(txt)
    if not pairs:
      continue
    ts_opt = _opt_float(turn.get("start"))
    ts = (
        ts_opt
        if ts_opt is not None
        else (words_out[-1].end if words_out else float(default_start))
    )
    te_opt = _opt_float(turn.get("end"))
    te = te_opt if te_opt is not None else (ts + 0.5)
    dur = max(0.05, te - ts)
    tot_chars = max(1, sum(len(w) for w, _ in pairs))
    cur = ts
    spk = turn.get("speaker")
    spk_str = str(spk).strip() if spk is not None else None
    if spk_str == "":
      spk_str = None
    for norm_w, disp_w in pairs:
      wd = dur * (len(norm_w) / tot_chars)
      words_out.append(
          types.WordSegment(
              word=norm_w,
              start=cur,
              end=cur + wd,
              speaker=spk_str,
              display_word=disp_w,
          )
      )
      cur += wd
  return words_out


class WhisperWordASR:
  """MIT/Apache-2.0 Whisper ASR backend producing WordSegments on CPU or GPU."""

  accepts_waveform_array: bool = True

  def __init__(
      self,
      model_name_or_path: str = "openai/whisper-large-v3-turbo",
      device: str = "cpu",
      batch_size: int = 4,
      chunk_seconds: int = 30,
      num_threads: int = 8,
      language: Optional[str] = None,
  ):
    self.model_name_or_path = model_name_or_path
    self.device = device
    self.batch_size = max(1, int(batch_size))
    self.chunk_seconds = max(5, int(chunk_seconds))
    self.num_threads = max(1, int(num_threads))
    self._language: Optional[str] = _normalize_language_arg(language)
    self.processor: Any = None
    self.model: Any = None
    self.last_detected_language: Optional[str] = self._language

  @property
  def language(self) -> Optional[str]:
    return self._language

  @language.setter
  def language(self, value: Optional[str]) -> None:
    self._language = _normalize_language_arg(value)

  def _ensure_loaded(self) -> None:
    if self.model is not None and self.processor is not None:
      return
    if torch is not None and self.device == "cpu":
      torch.set_num_threads(self.num_threads)
    from transformers import WhisperForConditionalGeneration
    from transformers import WhisperProcessor

    resolved_path = self.model_name_or_path
    if resolved_path == "openai/whisper-large-v3-turbo":
      model_root = os.environ.get(
          "DIARIZERS_MODEL_DIR", "/tmp/diarizers_models"
      )
      cand = os.path.join(model_root, "whisper_large_v3_turbo")
      if os.path.isdir(cand) and os.path.isfile(
          os.path.join(cand, "config.json")
      ):
        resolved_path = cand

    self.processor = WhisperProcessor.from_pretrained(resolved_path)
    use_fp16 = (
        torch is not None
        and str(self.device).startswith("cuda")
        and torch.cuda.is_available()
    )
    if use_fp16:
      self.model = WhisperForConditionalGeneration.from_pretrained(
          resolved_path, torch_dtype=torch.float16
      )
    else:
      self.model = WhisperForConditionalGeneration.from_pretrained(
          resolved_path
      )
    self.model.to(self.device)
    self.model.eval()

  def __call__(
      self,
      audio_input: Union[str, os.PathLike, np.ndarray, Tuple[np.ndarray, int]],
  ) -> List[types.WordSegment]:
    """Transcribes audio and returns dual-track WordSegments."""
    self.last_detected_language = self.language
    self._ensure_loaded()
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    if wav.size == 0:
      return []

    sr = 16000
    chunk_samples = self.chunk_seconds * sr
    chunks: List[np.ndarray] = []
    offsets: List[float] = []
    for s in range(0, len(wav), chunk_samples):
      chunks.append(wav[s:s + chunk_samples])
      offsets.append(s / float(sr))

    ts_pattern = re.compile(r"<\|(\d+\.\d+)\|>")
    words_out: List[types.WordSegment] = []
    lang_votes: Dict[str, int] = {}
    gen_cfg = getattr(self.model, "generation_config", None)
    is_multilingual = bool(getattr(gen_cfg, "is_multilingual", False))
    gen_kwargs: Dict[str, Any] = {"return_timestamps": True}
    auto_detected_lang: Optional[str] = None
    if is_multilingual:
      gen_kwargs["task"] = "transcribe"
      if self.language:
        gen_kwargs["language"] = self.language

    probe_indices, chunk_rms = _select_language_probe_chunks(chunks)
    max_chunk_rms = max(chunk_rms) if chunk_rms else 0.0
    can_detect_lang = (
        is_multilingual
        and self.language is None
        and hasattr(self.model, "detect_language")
        and hasattr(self.processor, "tokenizer")
    )
    if can_detect_lang and probe_indices and probe_indices != [0]:
      try:
        probe_chunks = [chunks[idx] for idx in probe_indices]
        p_inputs = self.processor(
            probe_chunks,
            sampling_rate=sr,
            return_tensors="pt",
            return_attention_mask=True,
        )
        p_feats = (
            p_inputs.input_features.to(self.device)
            if hasattr(p_inputs.input_features, "to")
            else p_inputs.input_features
        )
        if (
            torch is not None
            and hasattr(self.model, "dtype")
            and hasattr(p_feats, "to")
            and isinstance(self.model.dtype, torch.dtype)
        ):
          p_feats = p_feats.to(dtype=self.model.dtype)
        if torch is not None:
          with torch.no_grad():
            lang_ids = self.model.detect_language(p_feats)
        else:
          lang_ids = self.model.detect_language(p_feats)
        lid_list = (
            lang_ids.tolist() if hasattr(lang_ids, "tolist") else list(
                lang_ids
            )
        )
        if lid_list:
          toks = self.processor.tokenizer.convert_ids_to_tokens(
              [int(x) for x in lid_list]
          )
          probe_votes: Dict[str, float] = {}
          for p_idx, tok in zip(probe_indices, toks):
            parsed = _extract_whisper_language_token(str(tok))
            if parsed:
              weight = max(1e-6, chunk_rms[p_idx])
              probe_votes[parsed] = probe_votes.get(parsed, 0.0) + weight
          if probe_votes:
            auto_detected_lang = max(
                probe_votes.items(), key=lambda kv: kv[1]
            )[0]
            gen_kwargs["language"] = auto_detected_lang
      except Exception:
        auto_detected_lang = None

    # Skip pure digital-zero chunks only when the recording contains real audio
    # elsewhere (avoids Whisper silence hallucinations without affecting tests).
    active_chunk_indices = [
        idx for idx in range(len(chunks))
        if not (max_chunk_rms > 1e-3 and chunk_rms[idx] < 1e-6)
    ]
    if not active_chunk_indices:
      active_chunk_indices = list(range(len(chunks)))

    for b_start in range(0, len(active_chunk_indices), self.batch_size):
      b_idxs = active_chunk_indices[b_start:b_start + self.batch_size]
      b_chunks = [chunks[idx] for idx in b_idxs]
      b_offsets = [offsets[idx] for idx in b_idxs]
      inputs = self.processor(
          b_chunks,
          sampling_rate=sr,
          return_tensors="pt",
          return_attention_mask=True,
      )
      feats = (
          inputs.input_features.to(self.device)
          if hasattr(inputs.input_features, "to")
          else inputs.input_features
      )
      if (
          torch is not None
          and hasattr(self.model, "dtype")
          and hasattr(feats, "to")
          and isinstance(self.model.dtype, torch.dtype)
      ):
        feats = feats.to(dtype=self.model.dtype)
      attn_mask = (
          inputs.attention_mask.to(self.device)
          if hasattr(inputs.attention_mask, "to")
          else inputs.attention_mask
      )
      # Fast path when chunk 0 is the sole language probe: reuse batch 0 feats.
      if (
          b_start == 0
          and can_detect_lang
          and auto_detected_lang is None
          and probe_indices == [0]
      ):
        try:
          if torch is not None:
            with torch.no_grad():
              lang_ids = self.model.detect_language(feats[:1])
          else:
            lang_ids = self.model.detect_language(feats[:1])
          lid_list = (
              lang_ids.tolist() if hasattr(lang_ids, "tolist") else list(
                  lang_ids
              )
          )
          if lid_list:
            toks = self.processor.tokenizer.convert_ids_to_tokens(
                [int(lid_list[0])]
            )
            if toks:
              parsed_lang = _extract_whisper_language_token(str(toks[0]))
              if parsed_lang:
                auto_detected_lang = parsed_lang
                gen_kwargs["language"] = parsed_lang
        except Exception:
          auto_detected_lang = None
      if torch is not None:
        with torch.no_grad():
          out_ids = self.model.generate(
              feats,
              attention_mask=attn_mask,
              **gen_kwargs,
          )
      else:
        out_ids = self.model.generate(
            feats,
            attention_mask=attn_mask,
            **gen_kwargs,
        )
      seq_ids = (
          out_ids.tolist() if hasattr(out_ids, "tolist") else out_ids
      )
      decoded = self.processor.batch_decode(
          seq_ids,
          skip_special_tokens=False,
          decode_with_timestamps=True,
      )

      for raw_str, offset, chunk_wav in zip(decoded, b_offsets, b_chunks):
        chunk_dur = max(0.05, len(chunk_wav) / float(sr))
        det_lang = _extract_whisper_language_token(raw_str)
        cleaned = re.sub(
            r"<\|(?!\d+\.\d+\|)[a-zA-Z0-9_]+\|>", "", raw_str
        )
        parts = ts_pattern.split(cleaned)
        chunk_word_count = 0
        if len(parts) < 3:
          seg_pairs = _deduplicate_word_pairs(
              alignment.tokenize_with_display(cleaned, split_hyphens=True)
          )
          if seg_pairs:
            chunk_word_count += len(seg_pairs)
            dur = chunk_dur
            tot_c = max(1, sum(len(w) for w, _ in seg_pairs))
            cur_t = offset
            for norm_w, disp_w in seg_pairs:
              wd = dur * (len(norm_w) / tot_c)
              words_out.append(
                  types.WordSegment(
                      word=norm_w,
                      start=cur_t,
                      end=cur_t + wd,
                      display_word=disp_w,
                  )
              )
              cur_t += wd
        else:
          i = 1
          while i < len(parts):
            t_val = min(float(parts[i]), chunk_dur)
            seg_text = parts[i + 1] if (i + 1) < len(parts) else ""
            if seg_text.strip():
              t_end = (
                  min(float(parts[i + 2]), chunk_dur)
                  if (i + 2) < len(parts)
                  else min(chunk_dur, t_val + 2.5)
              )
              if t_end <= t_val:
                t_end = max(t_val + 0.05, min(chunk_dur, t_val + 1.0))
              seg_pairs = _deduplicate_word_pairs(
                  alignment.tokenize_with_display(
                      seg_text, split_hyphens=True
                  )
              )
              if seg_pairs:
                chunk_word_count += len(seg_pairs)
                tot_c = max(1, sum(len(w) for w, _ in seg_pairs))
                dur = max(0.05, t_end - t_val)
                cur_t = offset + t_val
                for norm_w, disp_w in seg_pairs:
                  wd = dur * (len(norm_w) / tot_c)
                  words_out.append(
                      types.WordSegment(
                          word=norm_w,
                          start=cur_t,
                          end=cur_t + wd,
                          display_word=disp_w,
                      )
                  )
                  cur_t += wd
            i += 2

        if det_lang:
          lang_votes[det_lang] = (
              lang_votes.get(det_lang, 0) + max(1, chunk_word_count)
          )

    if self.language:
      self.last_detected_language = self.language
    elif auto_detected_lang:
      self.last_detected_language = auto_detected_lang
    elif lang_votes:
      self.last_detected_language = max(
          lang_votes.items(), key=lambda kv: kv[1]
      )[0]
    elif str(self.model_name_or_path).endswith(".en"):
      self.last_detected_language = "en"
    else:
      self.last_detected_language = None

    return words_out


class FasterWhisperWordASR:
  """Fast CTranslate2 Whisper ASR backend (4-8x faster, optional dep).

  Requires ``faster-whisper`` (``pip install "diarizers[fast-asr]"``).
  Produces native word-level timestamps, word confidence probabilities,
  automatic language detection, built-in VAD filtering, and dual-track
  ``display_word`` preservation.
  """

  accepts_waveform_array: bool = True

  def __init__(
      self,
      model_name_or_path: str = "openai/whisper-large-v3-turbo",
      device: str = "auto",
      compute_type: Optional[str] = None,
      language: Optional[str] = None,
      beam_size: int = 5,
      vad_filter: bool = True,
      num_threads: int = 8,
  ):
    self.model_name_or_path = model_name_or_path
    self.device = device
    self.compute_type = compute_type
    self._language: Optional[str] = _normalize_language_arg(language)
    self.beam_size = max(1, int(beam_size))
    self.vad_filter = bool(vad_filter)
    self.num_threads = max(1, int(num_threads))
    self.model: Any = None
    self.last_detected_language: Optional[str] = self._language
    self.last_detected_language_probability: Optional[float] = None

  @property
  def language(self) -> Optional[str]:
    return self._language

  @language.setter
  def language(self, value: Optional[str]) -> None:
    self._language = _normalize_language_arg(value)

  def _resolve_device_and_compute(self) -> Tuple[str, int, str]:
    raw_dev = str(self.device or "auto").strip().lower()
    dev_idx = 0
    if raw_dev.startswith("cuda"):
      dev = "cuda"
      if ":" in raw_dev:
        try:
          dev_idx = int(raw_dev.split(":", 1)[1])
        except ValueError:
          dev_idx = 0
    elif raw_dev == "auto":
      has_cuda = torch is not None and torch.cuda.is_available()
      dev = "cuda" if has_cuda else "cpu"
    else:
      dev = "cpu"
    if self.compute_type:
      ctype = self.compute_type
    else:
      ctype = "float16" if dev == "cuda" else "int8"
    return dev, dev_idx, ctype

  def _ensure_loaded(self) -> None:
    if self.model is not None:
      return
    try:
      from faster_whisper import WhisperModel
    except ImportError as exc:
      raise ImportError(
          "FasterWhisperWordASR requires `faster-whisper`. Install via "
          '`pip install "diarizers[fast-asr]"` or use WhisperWordASR '
          "(asr_backend='transformers')."
      ) from exc

    dev, dev_idx, ctype = self._resolve_device_and_compute()
    resolved_model = resolve_faster_whisper_model(self.model_name_or_path)
    kwargs: Dict[str, Any] = {
        "device": dev,
        "compute_type": ctype,
        "cpu_threads": self.num_threads,
    }
    if dev == "cuda":
      kwargs["device_index"] = dev_idx
    self.model = WhisperModel(resolved_model, **kwargs)

  def __call__(
      self,
      audio_input: Union[str, os.PathLike, np.ndarray, Tuple[np.ndarray, int]],
  ) -> List[types.WordSegment]:
    """Transcribes audio with faster-whisper and returns WordSegments."""
    self.last_detected_language = self.language
    self.last_detected_language_probability = None
    self._ensure_loaded()
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    if wav.size == 0:
      return []

    transcribe_kwargs: Dict[str, Any] = {
        "beam_size": self.beam_size,
        "word_timestamps": True,
        "vad_filter": self.vad_filter,
    }
    if self.language:
      transcribe_kwargs["language"] = self.language

    segments, info = self.model.transcribe(wav, **transcribe_kwargs)
    det_lang = getattr(info, "language", None)
    det_prob = getattr(info, "language_probability", None)
    self.last_detected_language = self.language or (
        _normalize_language_arg(det_lang) if det_lang else None
    )
    self.last_detected_language_probability = _opt_float(det_prob)

    words_out: List[types.WordSegment] = []
    for seg in segments:
      seg_start = _opt_float(getattr(seg, "start", None))
      seg_end = _opt_float(getattr(seg, "end", None))
      seg_words = getattr(seg, "words", None)
      if seg_words:
        valid_objs = [
            (w_obj, _opt_str(getattr(w_obj, "word", None)).strip())
            for w_obj in seg_words
        ]
        valid_objs = [(w_obj, tok) for w_obj, tok in valid_objs if tok]
        if not valid_objs:
          continue
        bound_dicts = [
            {
                "start": getattr(w_obj, "start", None),
                "end": getattr(w_obj, "end", None),
            }
            for w_obj, _ in valid_objs
        ]
        fallback_start = (
            seg_start
            if seg_start is not None
            else (words_out[-1].end if words_out else 0.0)
        )
        resolved_bounds = _resolve_word_dict_bounds(
            bound_dicts,
            default_start=fallback_start,
            default_end=seg_end,
        )
        raw_entries: List[Tuple[str, str, float, float, Optional[float]]] = []
        pbuf = alignment._PunctuationBuffer()
        for (w_obj, raw_tok), (ws, raw_we) in zip(valid_objs, resolved_bounds):
          we = max(ws + 0.02, raw_we)
          conf = _opt_float(getattr(w_obj, "probability", None))
          pairs = alignment.tokenize_with_display(raw_tok, split_hyphens=True)
          if not pairs:
            suffix = pbuf.feed(raw_tok, has_prev=bool(raw_entries), spaced=True)
            if suffix is not None and raw_entries:
              p_n, p_d, p_s, p_e, p_c = raw_entries[-1]
              raw_entries[-1] = (p_n, p_d + suffix, p_s, max(p_e, we), p_c)
            continue
          prefix = pbuf.consume_prefix()
          pbuf.observe_token(raw_tok)
          if len(pairs) == 1:
            d_w = prefix + pairs[0][1] if prefix else pairs[0][1]
            raw_entries.append((pairs[0][0], d_w, ws, we, conf))
          else:
            tot_c = max(1, sum(len(n_w) for n_w, _ in pairs))
            dur = max(0.02, we - ws)
            cur_t = ws
            for idx_p, (n_w, d_w) in enumerate(pairs):
              wd = dur * (len(n_w) / tot_c)
              d_out = prefix + d_w if (idx_p == 0 and prefix) else d_w
              raw_entries.append((n_w, d_out, cur_t, cur_t + wd, conf))
              cur_t += wd
        leftover = pbuf.consume_prefix()
        if leftover and raw_entries:
          p_n, p_d, p_s, p_e, p_c = raw_entries[-1]
          raw_entries[-1] = (p_n, p_d + leftover, p_s, p_e, p_c)

        if not raw_entries:
          continue
        dedup_pairs = _deduplicate_word_pairs(
            [(e[0], e[1]) for e in raw_entries]
        )
        # Keep timestamps synchronized with surviving entries
        if len(dedup_pairs) == len(raw_entries):
          for n_w, d_w, ws, we, conf in raw_entries:
            words_out.append(
                types.WordSegment(
                    word=n_w,
                    start=ws,
                    end=we,
                    display_word=d_w,
                    confidence=conf,
                )
            )
        else:
          s_min = raw_entries[0][2]
          e_max = max(e[3] for e in raw_entries)
          dur = max(0.05, e_max - s_min)
          tot_c = max(1, sum(len(w) for w, _ in dedup_pairs))
          cur_t = s_min
          for n_w, d_w in dedup_pairs:
            wd = dur * (len(n_w) / tot_c)
            words_out.append(
                types.WordSegment(
                    word=n_w,
                    start=cur_t,
                    end=cur_t + wd,
                    display_word=d_w,
                )
            )
            cur_t += wd
      else:
        seg_text = _opt_str(getattr(seg, "text", None))
        seg_pairs = _deduplicate_word_pairs(
            alignment.tokenize_with_display(seg_text, split_hyphens=True)
        )
        if not seg_pairs:
          continue
        s_t = (
            seg_start
            if seg_start is not None
            else (words_out[-1].end if words_out else 0.0)
        )
        e_t = max(
            s_t + 0.05,
            seg_end if seg_end is not None else (s_t + 0.5),
        )
        dur = e_t - s_t
        tot_c = max(1, sum(len(w) for w, _ in seg_pairs))
        cur_t = s_t
        for n_w, d_w in seg_pairs:
          wd = dur * (len(n_w) / tot_c)
          words_out.append(
              types.WordSegment(
                  word=n_w,
                  start=cur_t,
                  end=cur_t + wd,
                  display_word=d_w,
              )
          )
          cur_t += wd

    return words_out


class AudioCppASR:
  """Local CPU ASR backend using audio.cpp CLI and Qwen3-ASR GGUF."""

  accepts_waveform_array: bool = True

  def __init__(
      self,
      gguf_model_path: str,
      audiocpp_cli_path: str = "audiocpp_cli",
      family: str = "qwen3_asr",
      threads: int = 8,
      chunk_seconds: int = 25,
  ):
    self.gguf_model_path = gguf_model_path
    self.audiocpp_cli_path = audiocpp_cli_path
    self.family = family
    self.threads = max(1, int(threads))
    self.chunk_seconds = max(5, int(chunk_seconds))
    self.last_detected_language: Optional[str] = None

  def __call__(
      self,
      audio_input: Union[str, os.PathLike, np.ndarray, Tuple[np.ndarray, int]],
  ) -> List[types.WordSegment]:
    """Transcribes audio in chunks via audiocpp_cli and returns WordSegments."""
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    if wav.size == 0:
      return []

    sr = 16000
    chunk_samples = self.chunk_seconds * sr
    words_out: List[types.WordSegment] = []

    with tempfile.TemporaryDirectory() as tmpdir:
      for s in range(0, len(wav), chunk_samples):
        chunk_wav = wav[s:s + chunk_samples]
        offset = s / float(sr)
        dur = len(chunk_wav) / float(sr)
        wav_path = os.path.join(tmpdir, "chunk.wav")
        txt_path = os.path.join(tmpdir, "chunk.txt")
        sf.write(wav_path, chunk_wav, sr)

        cmd = [
            self.audiocpp_cli_path,
            "--task",
            "asr",
            "--family",
            self.family,
            "--model",
            self.gguf_model_path,
            "--backend",
            "cpu",
            "--threads",
            str(self.threads),
            "--audio",
            wav_path,
            "--text-out",
            txt_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        if os.path.isfile(txt_path):
          with open(txt_path, "r", encoding="utf-8") as f:
            txt = f.read()
          seg_pairs = alignment.tokenize_with_display(txt)
          if seg_pairs:
            tot_c = max(1, sum(len(w) for w, _ in seg_pairs))
            cur_t = offset
            for norm_w, disp_w in seg_pairs:
              wd = dur * (len(norm_w) / tot_c)
              words_out.append(
                  types.WordSegment(
                      word=norm_w,
                      start=cur_t,
                      end=cur_t + wd,
                      display_word=disp_w,
                  )
              )
              cur_t += wd

    return words_out


class PrecomputedASR:
  """ASR adapter that returns precomputed WordSegments or turn transcripts."""

  def __init__(
      self,
      words_or_turns: Optional[Iterable[Any]] = None,
  ):
    self.words_or_turns = list(words_or_turns) if words_or_turns else []

  def __call__(
      self,
      audio_input: Any = None,
      words_or_turns: Optional[Iterable[Any]] = None,
  ) -> List[types.WordSegment]:
    del audio_input
    raw_items = (
        words_or_turns if words_or_turns is not None else self.words_or_turns
    )
    items = list(raw_items) if raw_items is not None else []
    if not items:
      return []
    first = items[0]
    if isinstance(first, types.WordSegment):
      return list(items)
    if isinstance(first, dict) and "word" in first:
      return word_dicts_to_word_segments(items)
    return turns_to_word_segments(items)
