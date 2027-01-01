"""Open-source Whisper-SCD, Turn-to-Diarize, and Hybrid Powerset-SCD Fusion.

Implements:
  - ``WhisperSCDASR``: joint ASR + speaker-change detection (``<st>`` tokens)
    using fine-tuned Whisper-SCD checkpoints or custom/precomputed decoders.
  - ``TurnToDiarizeDiarizer``: faithful Apache-2.0 implementation of
    Turn-to-Diarize (Xia et al., ICASSP 2022) combining ``<st>`` turn
    segmentation, one FlaxSpeaker/ECAPA embedding per turn, adjacent-turn
    cannot-link constrained ``SpectralClusterer``, and optional DiarizationLM
    post-processing.
  - ``fuse_powerset_with_scd``: Hybrid Powerset + ``<st>`` SCD boundary fusion
    to sharpen speaker transitions when voices are acoustically similar.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
  import torch
  import torch.nn.functional as F
except ImportError:  # pragma: no cover
  torch = None  # type: ignore
  F = None  # type: ignore

from diarizers import alignment
from diarizers import asr as asr_lib
from diarizers import configs
from diarizers import diarization
from diarizers import flaxsegment_backend
from diarizers import flaxspeaker_encoder
from diarizers import spectral
from diarizers import types


DEFAULT_WHISPER_SCD_MODEL = "diarizers-community/whisper-large-v3-turbo-scd"
DEFAULT_SCD_TOKEN = "<st>"
DEFAULT_SCD_ALIASES: Tuple[str, ...] = (
    "<st>",
    "<|st|>",
    "<sc>",
    "<|speaker_change|>",
)

_TS_PATTERN = re.compile(r"<\|(\d+\.\d+)\|>")


def parse_scd_transcript(
    raw_text: str,
    offset_sec: float = 0.0,
    chunk_dur_sec: float = 30.0,
    scd_token: str = DEFAULT_SCD_TOKEN,
    base_word_index: int = 0,
    scd_aliases: Optional[Sequence[str]] = None,
) -> Tuple[List[types.WordSegment], List[types.SpeakerChangeEvent]]:
  """Parses a Whisper-SCD decoded chunk into clean words and ``<st>`` events.

  Strips ``scd_token`` (and any configured aliases) from emitted
  ``WordSegment``s so lexical WER stays unaffected while recording exact
  ``SpeakerChangeEvent`` timestamps and word indices.
  """
  if not raw_text or not str(raw_text).strip():
    return [], []

  tok_candidates: List[str] = []
  for tok in (scd_token, *(scd_aliases or DEFAULT_SCD_ALIASES)):
    t_str = str(tok or "").strip()
    if t_str and t_str not in tok_candidates:
      tok_candidates.append(t_str)
  tok_candidates.sort(key=len, reverse=True)

  # Mask SCD markers BEFORE stripping non-timestamp Whisper control tokens.
  placeholder = " __DIARIZERS_SCD_MARKER__ "
  masked = str(raw_text)
  if tok_candidates:
    scd_pat = "|".join(re.escape(t) for t in tok_candidates)
    masked = re.sub(scd_pat, placeholder, masked)
  cleaned = re.sub(r"<\|(?!\d+\.\d+\|)[a-zA-Z0-9_]+\|>", "", masked)
  parts = _TS_PATTERN.split(cleaned)

  words_out: List[types.WordSegment] = []
  events_out: List[types.SpeakerChangeEvent] = []

  def _record_scd(t_sec: float) -> None:
    w_idx = base_word_index + len(words_out)
    if w_idx > base_word_index and (
        not events_out or events_out[-1].word_index != w_idx
    ):
      events_out.append(
          types.SpeakerChangeEvent(
              time_sec=float(t_sec),
              word_index=w_idx,
              confidence=1.0,
              source="whisper_scd",
          )
      )

  def _append_segment(seg_text: str, seg_start: float, seg_end: float) -> None:
    sub_turns = seg_text.split("__DIARIZERS_SCD_MARKER__")
    # Count lexical characters across all sub-turns for proportional timing.
    sub_pairs: List[List[Tuple[str, str]]] = [
        alignment.tokenize_with_display(st, split_hyphens=True)
        for st in sub_turns
    ]
    all_chars = sum(
        len(nw) for pair_list in sub_pairs for nw, _ in pair_list
    )
    if all_chars <= 0:
      if len(sub_turns) > 1:
        _record_scd(0.5 * (float(seg_start) + float(seg_end)))
      return
    dur = max(0.05, float(seg_end) - float(seg_start))
    cur_t = float(seg_start)
    for st_idx, pair_list in enumerate(sub_pairs):
      if st_idx > 0:
        _record_scd(cur_t)
      for norm_w, disp_w in pair_list:
        wd = dur * (len(norm_w) / float(all_chars))
        words_out.append(
            types.WordSegment(
                word=norm_w,
                start=cur_t,
                end=cur_t + wd,
                display_word=disp_w,
            )
        )
        cur_t += wd

  if len(parts) < 3:
    _append_segment(cleaned, offset_sec, offset_sec + max(0.05, chunk_dur_sec))
  else:
    i = 1
    while i < len(parts):
      t_val = min(float(parts[i]), chunk_dur_sec)
      seg_txt = parts[i + 1] if (i + 1) < len(parts) else ""
      if seg_txt.strip():
        has_next_ts = (i + 2) < len(parts)
        t_end_raw = (
            min(float(parts[i + 2]), chunk_dur_sec)
            if has_next_ts
            else min(chunk_dur_sec, t_val + 2.5)
        )
        # Pure SCD marker between consecutive timestamps (e.g.
        # <|1.20|><st><|1.20|>): preserve exact boundary timestamp.
        if seg_txt.replace("__DIARIZERS_SCD_MARKER__", "").strip() == "":
          t_mid = (
              0.5 * (t_val + t_end_raw)
              if (has_next_ts and t_end_raw >= t_val)
              else t_val
          )
          _record_scd(offset_sec + t_mid)
        else:
          t_end = t_end_raw
          if t_end <= t_val:
            t_end = max(t_val + 0.05, min(chunk_dur_sec, t_val + 1.0))
          _append_segment(seg_txt, offset_sec + t_val, offset_sec + t_end)
      i += 2

  # Drop trailing SCD markers that have no following spoken words in the chunk.
  max_valid_widx = base_word_index + len(words_out)
  events_out = [
      ev for ev in events_out
      if base_word_index < ev.word_index < max_valid_widx
  ]
  return words_out, events_out


class WhisperSCDASR:
  """Whisper-SCD ASR backend emitting WordSegments and ``<st>`` turn events.

  Seamlessly loads Hugging Face Whisper-SCD checkpoints (including exported
  ``whisper_scd`` models storing ``speaker_turn_token`` /
  ``speaker_turn_token_id`` / ``speaker_turn_token_mode`` in ``config.json``),
  optional ``faster-whisper`` CTranslate2 checkpoints, or custom ``decode_fn``
  / precomputed ``<st>`` transcripts for testing and offline evaluation.
  """

  accepts_waveform_array: bool = True

  def __init__(
      self,
      model_name_or_path: str = DEFAULT_WHISPER_SCD_MODEL,
      device: str = "cpu",
      batch_size: int = 4,
      chunk_seconds: int = 30,
      num_threads: int = 8,
      language: Optional[str] = None,
      scd_token: str = DEFAULT_SCD_TOKEN,
      decode_fn: Optional[Callable[[np.ndarray], str]] = None,
      precomputed_transcript: Optional[str] = None,
      backend: str = "auto",
  ):
    self.model_name_or_path = str(model_name_or_path)
    self.device = str(device)
    self.batch_size = max(1, int(batch_size))
    self.chunk_seconds = max(5, int(chunk_seconds))
    self.num_threads = max(1, int(num_threads))
    self.language = asr_lib._normalize_language_arg(language)
    self._explicit_scd_token = scd_token != DEFAULT_SCD_TOKEN
    self.scd_token = str(scd_token)
    self.scd_token_id: Optional[int] = None
    self.scd_token_mode: Optional[str] = None
    self.decode_fn = decode_fn
    self.precomputed_transcript = precomputed_transcript
    self.backend = str(backend or "auto").strip().lower()
    self._active_backend: Optional[str] = None
    self.processor: Any = None
    self.model: Any = None
    self._fw_model: Any = None
    self.last_detected_language: Optional[str] = self.language
    self.last_scd_events: List[types.SpeakerChangeEvent] = []
    self._sync_metadata_from_local_config()

  def _sync_metadata_from_local_config(self) -> None:
    """Reads ``speaker_turn_token*`` fields if ``model_name_or_path`` exists."""
    if not os.path.isdir(self.model_name_or_path):
      return
    cfg_path = os.path.join(self.model_name_or_path, "config.json")
    if not os.path.isfile(cfg_path):
      return
    try:
      with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    except Exception:
      return
    self._apply_scd_metadata(
        token=raw.get("speaker_turn_token"),
        token_id=raw.get("speaker_turn_token_id"),
        token_mode=raw.get("speaker_turn_token_mode"),
    )

  def _apply_scd_metadata(
      self,
      token: Optional[str] = None,
      token_id: Optional[Any] = None,
      token_mode: Optional[str] = None,
  ) -> None:
    if token and not self._explicit_scd_token:
      self.scd_token = str(token)
    if token_id is not None:
      try:
        self.scd_token_id = int(token_id)
      except (TypeError, ValueError):
        pass
    if token_mode:
      self.scd_token_mode = str(token_mode)

  def _scd_aliases(self) -> Tuple[str, ...]:
    aliases: List[str] = [self.scd_token, *DEFAULT_SCD_ALIASES]
    if self.scd_token_mode == "repurpose_startoflm":
      aliases.append("<|startoflm|>")
    out: List[str] = []
    for a in aliases:
      if a and a not in out:
        out.append(a)
    return tuple(out)

  def _resolve_backend(self) -> str:
    if self.backend in ("transformers", "faster-whisper"):
      return self.backend
    if os.path.isdir(self.model_name_or_path):
      has_ct2 = os.path.isfile(
          os.path.join(self.model_name_or_path, "model.bin")
      )
      has_hf = os.path.isfile(
          os.path.join(self.model_name_or_path, "model.safetensors")
      ) or os.path.isfile(
          os.path.join(self.model_name_or_path, "pytorch_model.bin")
      )
      if has_ct2 and not has_hf:
        return "faster-whisper"
    return "transformers"

  def _ensure_unsuppressed_scd_token(self) -> None:
    """Ensures ``scd_token_id`` is not masked during Whisper generation."""
    if self.model is None:
      return
    cfg = getattr(self.model, "config", None)
    if cfg is not None:
      self._apply_scd_metadata(
          token=getattr(cfg, "speaker_turn_token", None),
          token_id=getattr(cfg, "speaker_turn_token_id", None),
          token_mode=getattr(cfg, "speaker_turn_token_mode", None),
      )
    if self.scd_token_id is None and self.processor is not None:
      tok = getattr(self.processor, "tokenizer", None)
      if tok is not None:
        tid = tok.convert_tokens_to_ids(self.scd_token)
        unk = getattr(tok, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk:
          self.scd_token_id = tid
    if self.scd_token_id is None:
      return
    gen_cfg = getattr(self.model, "generation_config", None)
    if gen_cfg is None:
      return
    for attr in ("suppress_tokens", "begin_suppress_tokens"):
      vals = getattr(gen_cfg, attr, None)
      if isinstance(vals, list) and self.scd_token_id in vals:
        setattr(
            gen_cfg,
            attr,
            [int(t) for t in vals if int(t) != int(self.scd_token_id)],
        )

  def _ensure_loaded(self) -> None:
    chosen = self._resolve_backend()
    if chosen == "faster-whisper":
      if self._fw_model is not None:
        return
      from faster_whisper import WhisperModel

      fw_dev = "cuda" if self.device.startswith("cuda") else "cpu"
      compute = "float16" if fw_dev == "cuda" else "int8"
      self._fw_model = WhisperModel(
          self.model_name_or_path,
          device=fw_dev,
          compute_type=compute,
          cpu_threads=self.num_threads,
      )
      self._active_backend = "faster-whisper"
      return

    if self.model is not None and self.processor is not None:
      return
    if torch is not None and self.device == "cpu":
      torch.set_num_threads(self.num_threads)
    from transformers import WhisperForConditionalGeneration
    from transformers import WhisperProcessor

    self.processor = WhisperProcessor.from_pretrained(self.model_name_or_path)
    use_fp16 = (
        torch is not None
        and self.device.startswith("cuda")
        and torch.cuda.is_available()
    )
    if use_fp16:
      self.model = WhisperForConditionalGeneration.from_pretrained(
          self.model_name_or_path, torch_dtype=torch.float16
      )
    else:
      self.model = WhisperForConditionalGeneration.from_pretrained(
          self.model_name_or_path
      )
    self._ensure_unsuppressed_scd_token()
    self.model.to(self.device)
    self.model.eval()
    self._active_backend = "transformers"

  def _transcribe_faster_whisper(
      self, wav: np.ndarray
  ) -> Tuple[List[types.WordSegment], List[types.SpeakerChangeEvent]]:
    """Decodes audio with a CTranslate2 ``faster-whisper`` SCD checkpoint."""
    fw_kwargs: Dict[str, Any] = {"without_timestamps": False}
    if self.language:
      fw_kwargs["language"] = self.language
    if self.scd_token_id is not None:
      fw_kwargs["suppress_tokens"] = [-1]
    segments, info = self._fw_model.transcribe(wav, **fw_kwargs)
    all_words: List[types.WordSegment] = []
    all_events: List[types.SpeakerChangeEvent] = []
    aliases = self._scd_aliases()
    for seg in segments:
      seg_txt = str(getattr(seg, "text", "") or "")
      s_t = float(getattr(seg, "start", 0.0))
      e_t = max(s_t + 0.05, float(getattr(seg, "end", s_t + 0.05)))
      c_words, c_events = parse_scd_transcript(
          seg_txt,
          offset_sec=s_t,
          chunk_dur_sec=e_t - s_t,
          scd_token=self.scd_token,
          base_word_index=len(all_words),
          scd_aliases=aliases,
      )
      all_words.extend(c_words)
      all_events.extend(c_events)
    if self.language:
      self.last_detected_language = self.language
    elif info is not None and getattr(info, "language", None):
      self.last_detected_language = str(info.language)
    self.last_scd_events = all_events
    return all_words, all_events

  def transcribe_with_scd(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
  ) -> Tuple[List[types.WordSegment], List[types.SpeakerChangeEvent]]:
    """Transcribes audio into ``(WordSegments, SpeakerChangeEvents)``."""
    self.last_scd_events = []
    self.last_detected_language = self.language
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    if wav.size == 0:
      return [], []
    dur_sec = float(len(wav)) / 16000.0
    aliases = self._scd_aliases()

    if self.precomputed_transcript is not None:
      words, events = parse_scd_transcript(
          self.precomputed_transcript,
          offset_sec=0.0,
          chunk_dur_sec=dur_sec,
          scd_token=self.scd_token,
          scd_aliases=aliases,
      )
      self.last_scd_events = events
      return words, events

    if self.decode_fn is not None:
      raw_text = str(self.decode_fn(wav))
      words, events = parse_scd_transcript(
          raw_text,
          offset_sec=0.0,
          chunk_dur_sec=dur_sec,
          scd_token=self.scd_token,
          scd_aliases=aliases,
      )
      self.last_scd_events = events
      return words, events

    self._ensure_loaded()
    aliases = self._scd_aliases()
    if self._active_backend == "faster-whisper":
      return self._transcribe_faster_whisper(wav)

    sr = 16000
    chunk_samples = self.chunk_seconds * sr
    chunks: List[np.ndarray] = []
    offsets: List[float] = []
    for s in range(0, len(wav), chunk_samples):
      chunks.append(wav[s:s + chunk_samples])
      offsets.append(s / float(sr))

    gen_cfg = getattr(self.model, "generation_config", None)
    is_multi = bool(getattr(gen_cfg, "is_multilingual", False))
    gen_kwargs: Dict[str, Any] = {"return_timestamps": True}
    if is_multi:
      gen_kwargs["task"] = "transcribe"
      if self.language:
        gen_kwargs["language"] = self.language

    all_words: List[types.WordSegment] = []
    all_events: List[types.SpeakerChangeEvent] = []
    lang_votes: Dict[str, int] = {}

    for b0 in range(0, len(chunks), self.batch_size):
      b_chunks = chunks[b0:b0 + self.batch_size]
      b_offsets = offsets[b0:b0 + self.batch_size]
      inputs = self.processor(
          b_chunks,
          sampling_rate=sr,
          return_tensors="pt",
          return_attention_mask=True,
      )
      feats = inputs.input_features
      attn_mask = inputs.attention_mask
      if hasattr(feats, "to"):
        feats = feats.to(self.device)
      if hasattr(attn_mask, "to"):
        attn_mask = attn_mask.to(self.device)
      if torch is not None:
        with torch.no_grad():
          out_ids = self.model.generate(
              feats, attention_mask=attn_mask, **gen_kwargs
          )
      else:
        out_ids = self.model.generate(
            feats, attention_mask=attn_mask, **gen_kwargs
        )
      seq_ids = out_ids.tolist() if hasattr(out_ids, "tolist") else out_ids
      decoded = self.processor.batch_decode(
          seq_ids, skip_special_tokens=False, decode_with_timestamps=True
      )
      for raw_str, off_s, ch_wav in zip(decoded, b_offsets, b_chunks):
        det_lang = asr_lib._extract_whisper_language_token(raw_str)
        c_words, c_events = parse_scd_transcript(
            raw_str,
            offset_sec=off_s,
            chunk_dur_sec=max(0.05, len(ch_wav) / float(sr)),
            scd_token=self.scd_token,
            base_word_index=len(all_words),
            scd_aliases=aliases,
        )
        all_words.extend(c_words)
        all_events.extend(c_events)
        if det_lang:
          lang_votes[det_lang] = lang_votes.get(det_lang, 0) + max(
              1, len(c_words)
          )

    if self.language:
      self.last_detected_language = self.language
    elif lang_votes:
      self.last_detected_language = max(
          lang_votes.items(), key=lambda kv: kv[1]
      )[0]
    self.last_scd_events = all_events
    return all_words, all_events

  def __call__(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
  ) -> List[types.WordSegment]:
    """Pipeline Stage 1 entrypoint returning clean lexical WordSegments."""
    words, _ = self.transcribe_with_scd(audio_input)
    return words


def fuse_powerset_with_scd(
    frame_probs: np.ndarray,
    frame_dt: float,
    scd_events: Sequence[Union[types.SpeakerChangeEvent, float]],
    scd_boost: float = 0.35,
    window_sec: float = 0.40,
    min_segment_sec: float = 0.25,
    acoustic_scd_probs: Optional[np.ndarray] = None,
    acoustic_scd_weight: float = 0.5,
) -> np.ndarray:
  """Hybrid Powerset + ``<st>`` SCD boundary fusion on ``(T, K)`` frame probs.

  Uses Whisper-SCD ``<st>`` turn boundaries (optionally corroborated by
  FlaxSegment frame-level ``acoustic_scd_probs``) to:
    1. Snap sluggish smoothed speaker transitions sharply onto ``t_b`` when
       adjacent sides favor different speakers.
    2. Break same-speaker acoustic collapse when voices are acoustically
       similar by boosting the runner-up speaker candidate on the more
       ambiguous side of a confident ``<st>`` boundary.
  """
  probs = np.asarray(frame_probs, dtype=np.float32)
  if probs.ndim != 2 or probs.shape[0] < 4 or probs.shape[1] < 2:
    return probs.copy()
  if not scd_events:
    return probs.copy()

  dt = max(1e-6, float(frame_dt))
  n_frames, n_k = probs.shape
  out = probs.copy()

  parsed: List[Tuple[float, float]] = []
  for ev in scd_events:
    if isinstance(ev, types.SpeakerChangeEvent):
      parsed.append((float(ev.time_sec), float(ev.confidence)))
    else:
      parsed.append((float(ev), 1.0))
  parsed.sort(key=lambda item: item[0])

  ac_scd: Optional[np.ndarray] = None
  if acoustic_scd_probs is not None:
    ac_arr = np.asarray(acoustic_scd_probs, dtype=np.float32).reshape(-1)
    if ac_arr.size > 0:
      ac_scd = ac_arr

  win_f = max(2, int(round(float(window_sec) / dt)))
  min_seg_f = max(2, int(round(float(min_segment_sec) / dt)))
  boost = max(0.0, min(1.0, float(scd_boost)))

  # Build inter-<st> segment intervals [seg_s, seg_e)
  cut_frames: List[Tuple[int, float]] = []
  for t_b, conf in parsed:
    f_b = int(round(t_b / dt))
    if f_b < min_seg_f or f_b > n_frames - min_seg_f:
      continue
    if cut_frames and (f_b - cut_frames[-1][0]) < min_seg_f:
      if conf > cut_frames[-1][1]:
        cut_frames[-1] = (f_b, conf)
      continue
    cut_frames.append((f_b, conf))

  if not cut_frames:
    return out

  bounds = [0] + [f_b for f_b, _ in cut_frames] + [n_frames]
  for idx, (f_b, conf) in enumerate(cut_frames):
    eff_conf = max(0.0, min(1.0, float(conf)))
    if ac_scd is not None:
      ac_pos = int(
          round(f_b * (float(len(ac_scd)) / float(max(1, n_frames))))
      )
      lo_a = max(0, ac_pos - 2)
      hi_a = min(len(ac_scd), ac_pos + 3)
      ac_peak = float(np.max(ac_scd[lo_a:hi_a])) if hi_a > lo_a else 0.5
      w_a = max(0.0, min(1.0, float(acoustic_scd_weight)))
      eff_conf = (1.0 - w_a) * eff_conf + w_a * ac_peak
    if eff_conf <= 0.1:
      continue

    seg_l_s = bounds[idx]
    seg_r_e = bounds[idx + 2]
    l0 = max(seg_l_s, f_b - 2 * win_f)
    r1 = min(seg_r_e, f_b + 2 * win_f)
    if f_b <= l0 or r1 <= f_b:
      continue

    # Measure stable acoustic side distributions outside immediate smear zone.
    l_core_end = max(l0 + 1, f_b - max(1, win_f // 2))
    r_core_start = min(r1 - 1, f_b + max(1, win_f // 2))
    p_left = np.mean(out[l0:l_core_end], axis=0)
    p_right = np.mean(out[r_core_start:r1], axis=0)
    spk_l = int(np.argmax(p_left))
    spk_r = int(np.argmax(p_right))

    if spk_l != spk_r:
      # Sharpen transition directly at f_b within +-win_f
      half_w = max(1, min(win_f, f_b - seg_l_s, seg_r_e - f_b))
      alpha = 0.5 + 0.5 * eff_conf
      out[f_b - half_w:f_b] = (
          (1.0 - alpha) * out[f_b - half_w:f_b] + alpha * p_left[None, :]
      )
      out[f_b:f_b + half_w] = (
          (1.0 - alpha) * out[f_b:f_b + half_w] + alpha * p_right[None, :]
      )
    elif boost > 0.0:
      # Same top-1 speaker on both sides despite <st>: resolve acoustic
      # similarity by checking runner-up margin on left vs right segment.
      ord_l = np.argsort(-p_left)
      ord_r = np.argsort(-p_right)
      margin_l = float(p_left[ord_l[0]] - p_left[ord_l[1]])
      margin_r = float(p_right[ord_r[0]] - p_right[ord_r[1]])
      alt_l = int(ord_l[1])
      alt_r = int(ord_r[1])
      delta = boost * eff_conf
      if margin_r <= margin_l and float(p_right[alt_r]) >= 0.08:
        seg_slice = out[f_b:seg_r_e]
        seg_slice[:, alt_r] = np.clip(seg_slice[:, alt_r] + delta, 0.0, 1.0)
        seg_slice[:, spk_r] = np.clip(
            seg_slice[:, spk_r] - 0.5 * delta, 0.0, 1.0
        )
        out[f_b:seg_r_e] = seg_slice
      elif float(p_left[alt_l]) >= 0.08:
        seg_slice = out[seg_l_s:f_b]
        seg_slice[:, alt_l] = np.clip(seg_slice[:, alt_l] + delta, 0.0, 1.0)
        seg_slice[:, spk_l] = np.clip(
            seg_slice[:, spk_l] - 0.5 * delta, 0.0, 1.0
        )
        out[seg_l_s:f_b] = seg_slice

  return np.clip(out, 0.0, 1.0).astype(np.float32)


class TurnToDiarizeDiarizer:
  """Open-source Turn-to-Diarize engine (Xia et al., ICASSP 2022).

  Segments audio at detected ``<st>`` speaker-change boundaries, extracts one
  speaker embedding per turn (``FlaxSpeaker`` or ``ECAPA-TDNN``), and runs
  adjacent-turn cannot-link constrained ``SpectralClusterer``.
  """

  accepts_waveform_array: bool = True

  def __init__(
      self,
      preset: Optional[configs.DiarizationPreset] = None,
      encoder: Optional[Any] = None,
      asr_scd: Optional[WhisperSCDASR] = None,
      segmentation_model: Optional[Any] = None,
      device: str = "cpu",
      min_turn_sec: float = 0.35,
      max_turn_sec: float = 8.0,
      scd_threshold: float = 0.50,
  ):
    self.preset = preset or configs.TURN_TO_DIARIZE_PRESET
    self.device = str(device)
    self.encoder = encoder
    self.asr_scd = asr_scd
    self._seg_mod = (
        segmentation_model
        if segmentation_model is not None
        and not isinstance(segmentation_model, str)
        else None
    )
    self.segmentation_model_spec = (
        segmentation_model
        if isinstance(segmentation_model, str)
        else self.preset.segmentation_model
    )
    self.min_turn_sec = max(0.05, float(min_turn_sec))
    self.max_turn_sec = max(self.min_turn_sec * 2.0, float(max_turn_sec))
    self.scd_threshold = float(scd_threshold)

    self.clusterer = spectral.SpectralClusterer(
        min_clusters=max(1, int(self.preset.min_clusters)),
        max_clusters=max(2, int(self.preset.max_clusters)),
        p_percentile=float(self.preset.p_percentile),
        gaussian_blur_sigma=float(self.preset.gaussian_blur_sigma),
        eigen_threshold=float(self.preset.eigen_threshold),
    )
    self.last_frame_probs: Optional[np.ndarray] = None
    self.last_raw_frame_probs: Optional[np.ndarray] = None
    self.last_frame_dt: float = 0.02
    self.last_duration_sec: float = 0.0
    self.last_scd_events: List[types.SpeakerChangeEvent] = []
    self.last_cannot_link_pairs: List[Tuple[int, int]] = []
    self.last_turn_boundaries: List[Tuple[float, float]] = []

  def _ensure_encoder(self) -> Any:
    if self.encoder is not None:
      return self.encoder
    name = self.preset.encoder_name
    if flaxspeaker_encoder.is_flaxspeaker_model_id(name):
      self.encoder = (
          flaxspeaker_encoder.FlaxSpeakerERes2Conformer.from_pretrained(
              name, device=self.device
          )
      )
    else:
      self.encoder = diarization.SpeechBrainECAPATDNN.from_pretrained(
          name, device=self.device
      )
    return self.encoder

  def _detect_acoustic_scd_events(
      self, wav: np.ndarray, sample_rate: int = 16000
  ) -> List[types.SpeakerChangeEvent]:
    """Fallback SCD peak detection using FlaxSegment ``scd_logits``."""
    seg_mod = self._seg_mod
    if seg_mod is None and self.segmentation_model_spec:
      if flaxsegment_backend.is_flaxsegment_model_id(
          self.segmentation_model_spec
      ):
        try:
          seg_mod = flaxsegment_backend.FlaxSegmentModel.from_pretrained(
              self.segmentation_model_spec, device=self.device
          )
          self._seg_mod = seg_mod
        except Exception:
          seg_mod = None
    if seg_mod is None or not hasattr(seg_mod, "forward_with_scd"):
      return []

    chunk_samp = 10 * sample_rate
    all_probs: List[np.ndarray] = []
    for s in range(0, len(wav), chunk_samp):
      c = wav[s:s + chunk_samp]
      orig_len = len(c)
      if orig_len < chunk_samp:
        c = np.pad(c, (0, chunk_samp - orig_len))
      if getattr(seg_mod, "is_onnx_runner", False) or torch is None:
        _, scd_l = seg_mod.forward_with_scd(c[None, :].astype(np.float32))
        probs_c = flaxsegment_backend.scd_logits_to_probs_np(scd_l[0])
      else:
        with torch.no_grad():
          inp = torch.from_numpy(c[None, :].astype(np.float32)).to(self.device)
          _, scd_l = seg_mod.forward_with_scd(inp)
          probs_c = flaxsegment_backend.scd_logits_to_probs_np(
              scd_l[0].detach().cpu().numpy()
          )
      keep_f = max(1, int(round(len(probs_c) * (orig_len / float(chunk_samp)))))
      all_probs.append(probs_c[:keep_f])
    if not all_probs:
      return []
    merged = np.concatenate(all_probs, axis=0)
    frame_dt = 1.0 / float(getattr(seg_mod, "frame_rate_hz", 50.0))
    peaks = flaxsegment_backend.detect_scd_peaks(
        merged,
        frame_dt=frame_dt,
        threshold=self.scd_threshold,
        min_distance_sec=max(0.5, self.min_turn_sec),
    )
    return [
        types.SpeakerChangeEvent(
            time_sec=t_sec,
            word_index=-1,
            confidence=conf,
            source="flaxsegment_scd",
        )
        for t_sec, conf in peaks
    ]

  def _build_turns_and_constraints(
      self,
      duration_sec: float,
      scd_events: Sequence[Union[types.SpeakerChangeEvent, float]],
  ) -> Tuple[List[Tuple[float, float]], List[Tuple[int, int]]]:
    """Converts ``<st>`` boundaries into turn spans and cannot-link pairs."""
    cuts: List[float] = []
    for ev in scd_events:
      t = float(ev.time_sec if isinstance(ev, types.SpeakerChangeEvent) else ev)
      if self.min_turn_sec <= t <= (duration_sec - self.min_turn_sec):
        if not cuts or (t - cuts[-1]) >= self.min_turn_sec:
          cuts.append(t)
    cuts.sort()

    raw_turns: List[Tuple[float, float]] = []
    prev = 0.0
    for c in cuts:
      if c > prev:
        raw_turns.append((prev, c))
        prev = c
    if duration_sec > prev:
      raw_turns.append((prev, duration_sec))
    if not raw_turns and duration_sec > 0.0:
      raw_turns.append((0.0, duration_sec))

    # Sub-split very long turns (> max_turn_sec) WITHOUT cannot-link between
    # internal splits, while preserving cannot-link across true <st> turns!
    spans: List[Tuple[float, float]] = []
    turn_group_ids: List[int] = []
    for g_idx, (s, e) in enumerate(raw_turns):
      dur = e - s
      if dur <= self.max_turn_sec:
        spans.append((s, e))
        turn_group_ids.append(g_idx)
      else:
        n_sub = max(2, int(math.ceil(dur / self.max_turn_sec)))
        sub_dt = dur / float(n_sub)
        for k in range(n_sub):
          spans.append((s + k * sub_dt, min(e, s + (k + 1) * sub_dt)))
          turn_group_ids.append(g_idx)

    cannot_link: List[Tuple[int, int]] = []
    for i in range(len(spans) - 1):
      if turn_group_ids[i] != turn_group_ids[i + 1]:
        cannot_link.append((i, i + 1))
    return spans, cannot_link

  def _encode_turns(
      self,
      wav: np.ndarray,
      spans: Sequence[Tuple[float, float]],
      sample_rate: int = 16000,
  ) -> np.ndarray:
    """Extracts one L2-normalized speaker embedding per turn span."""
    encoder = self._ensure_encoder()
    is_fs = bool(getattr(encoder, "is_flaxspeaker_encoder", False))
    tracks: List[np.ndarray] = []
    for s_sec, e_sec in spans:
      i0 = max(0, int(round(s_sec * sample_rate)))
      i1 = min(len(wav), max(i0 + 320, int(round(e_sec * sample_rate))))
      seg_wav = wav[i0:i1]
      if is_fs:
        fb = flaxspeaker_encoder.compute_flaxspeaker_log_mel(
            seg_wav, sample_rate=sample_rate, apply_agc=True, apply_cmvn=True
        )
      else:
        fb_raw = diarization.compute_log_mel_fbank(
            seg_wav, sample_rate=sample_rate, apply_cmvn=True
        )
        fb = (
            fb_raw.numpy()
            if hasattr(fb_raw, "numpy")
            else np.asarray(fb_raw, dtype=np.float32)
        )
      if fb.shape[0] < 10:
        pad_n = 10 - fb.shape[0]
        fb = np.pad(fb, ((0, pad_n), (0, 0)), mode="edge")
      tracks.append(np.asarray(fb, dtype=np.float32))

    # Encode via PyTorch or NumPy mock encoder cleanly
    embs_out: List[np.ndarray] = []
    is_torch_mod = (
        torch is not None
        and isinstance(encoder, torch.nn.Module)
    )
    for fb in tracks:
      if is_torch_mod:
        with torch.no_grad():
          x_t = torch.from_numpy(fb).unsqueeze(0).to(self.device)
          if is_fs:
            m_t = torch.ones((1, fb.shape[0]), device=self.device)
            raw = encoder(x_t, mask=m_t)
          else:
            raw = encoder(x_t)
          if isinstance(raw, torch.Tensor):
            emb = F.normalize(raw, p=2, dim=-1).cpu().numpy()[0]
          else:
            emb = spectral.l2_normalize_rows(
                np.asarray(raw, dtype=np.float32).reshape(1, -1)
            )[0]
      else:
        raw = encoder(fb[None, :, :])
        emb = spectral.l2_normalize_rows(
            np.asarray(raw, dtype=np.float32).reshape(1, -1)
        )[0]
      embs_out.append(emb.astype(np.float32))
    return spectral.l2_normalize_rows(np.stack(embs_out, axis=0))

  def __call__(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
      num_speakers: Optional[int] = None,
      min_speakers: Optional[int] = None,
      max_speakers: Optional[int] = None,
      scd_events: Optional[Sequence[Union[types.SpeakerChangeEvent, float]]] = (
          None
      ),
  ) -> List[types.SpeakerTurn]:
    """Segments audio by ``<st>`` turns and clusters with cannot-link."""
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    dur_sec = float(len(wav)) / 16000.0
    self.last_duration_sec = dur_sec
    self.last_frame_probs = None
    self.last_raw_frame_probs = None
    self.last_cannot_link_pairs = []
    self.last_turn_boundaries = []
    if wav.size == 0:
      return []

    resolved_events: List[types.SpeakerChangeEvent] = []
    if scd_events is not None:
      for ev in scd_events:
        if isinstance(ev, types.SpeakerChangeEvent):
          resolved_events.append(ev)
        else:
          resolved_events.append(
              types.SpeakerChangeEvent(
                  time_sec=float(ev), word_index=-1, source="external"
              )
          )
    elif self.asr_scd is not None:
      if self.asr_scd.last_scd_events:
        resolved_events = list(self.asr_scd.last_scd_events)
      else:
        _, resolved_events = self.asr_scd.transcribe_with_scd(wav)
    else:
      resolved_events = self._detect_acoustic_scd_events(wav, sample_rate=16000)
    self.last_scd_events = resolved_events

    spans, cannot_link = self._build_turns_and_constraints(
        dur_sec, resolved_events
    )
    self.last_turn_boundaries = spans
    self.last_cannot_link_pairs = cannot_link
    if not spans:
      return []

    turn_embs = self._encode_turns(wav, spans, sample_rate=16000)
    if len(spans) == 1:
      labels = np.array([0], dtype=np.int32)
    else:
      if min_speakers is not None or max_speakers is not None:
        cl = spectral.SpectralClusterer(
            min_clusters=min_speakers or self.preset.min_clusters,
            max_clusters=max_speakers or self.preset.max_clusters,
            p_percentile=self.preset.p_percentile,
            gaussian_blur_sigma=self.preset.gaussian_blur_sigma,
            eigen_threshold=self.preset.eigen_threshold,
        )
      else:
        cl = self.clusterer
      labels = cl.predict(
          turn_embs,
          num_clusters=num_speakers,
          cannot_link_pairs=cannot_link,
      )

    # Normalize speaker IDs in order of first appearance (1-indexed strings).
    remap: Dict[int, int] = {}
    norm_lbls: List[int] = []
    for raw_l in labels.tolist():
      if raw_l not in remap:
        remap[raw_l] = len(remap)
      norm_lbls.append(remap[raw_l])
    norm_arr = np.asarray(norm_lbls, dtype=np.int32)
    n_k = max(1, len(remap))

    # Build soft per-frame probabilities (50 Hz) from turn-centroid cosines.
    cents, _ = spectral.compute_weighted_centroids(turn_embs, norm_arr)
    sim = turn_embs @ cents.T  # (N_turns, K)
    sim_probs = np.exp(4.0 * (sim - np.max(sim, axis=1, keepdims=True)))
    sim_probs = sim_probs / np.maximum(
        np.sum(sim_probs, axis=1, keepdims=True), 1e-8
    )

    dt = 0.02
    n_frames = max(1, int(math.ceil(dur_sec / dt)))
    frame_p = np.zeros((n_frames, n_k), dtype=np.float32)
    for idx, (s_sec, e_sec) in enumerate(spans):
      f0 = max(0, min(n_frames, int(round(s_sec / dt))))
      f1 = max(f0 + 1, min(n_frames, int(round(e_sec / dt))))
      row_p = sim_probs[idx].copy()
      # Ensure assigned speaker is the strict argmax in its turn span.
      k_ass = norm_lbls[idx]
      row_p[k_ass] = max(float(row_p[k_ass]), float(np.max(row_p)) + 0.05)
      row_p = row_p / max(1e-8, float(np.sum(row_p)))
      frame_p[f0:f1] = row_p[None, :]
    self.last_raw_frame_probs = frame_p
    self.last_frame_probs = frame_p
    self.last_frame_dt = dt

    turns_out: List[types.SpeakerTurn] = []
    for (s_sec, e_sec), k_idx in zip(spans, norm_lbls):
      spk_str = str(k_idx + 1)
      if turns_out and turns_out[-1].speaker == spk_str:
        turns_out[-1].end = e_sec
      else:
        turns_out.append(
            types.SpeakerTurn(start=s_sec, end=e_sec, speaker=spk_str)
        )
    return turns_out

  def diarize_transcript(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
      utterance_id: str = "audio",
      num_speakers: Optional[int] = None,
      llm_refiner: Optional[Any] = None,
      prompt_config: Optional[configs.PromptConfig] = None,
  ) -> types.DiarizedTranscript:
    """Runs Whisper-SCD + Turn-to-Diarize + optional DiarizationLM."""
    wav = diarization.load_audio_16k(audio_input, target_sr=16000)
    asr_engine = self.asr_scd or WhisperSCDASR(device=self.device)
    words, scd_events = asr_engine.transcribe_with_scd(wav)
    turns = self(wav, num_speakers=num_speakers, scd_events=scd_events)

    p_cfg = prompt_config or configs.DEFAULT_PROMPT_CONFIG
    acoustic_spks = alignment.assign_speakers(
        words, turns, normalize_speaker_ids=True
    )
    word_strs = [w.word for w in words]
    hyp_text = " ".join(word_strs)
    hyp_spk = " ".join(acoustic_spks)

    if llm_refiner is not None and word_strs:
      raw_tpst, lg_tpst, _ = llm_refiner.refine_utterance(
          hyp_text=hyp_text, hyp_spk=hyp_spk, utt_id=utterance_id
      )
    else:
      raw_tpst = hyp_spk
      lg_tpst = hyp_spk

    active_tpst = lg_tpst if p_cfg.use_locality_gate else raw_tpst
    final_spks = active_tpst.split()
    if len(final_spks) != len(words):
      final_spks = acoustic_spks

    d_words = [
        types.DiarizedWord(
            word=w.word,
            start=w.start,
            end=w.end,
            acoustic_speaker=a_s,
            speaker=f_s,
            display_word=w.display_word,
        )
        for w, a_s, f_s in zip(words, acoustic_spks, final_spks)
    ]
    before_s = alignment.create_diarized_text(
        word_strs,
        acoustic_spks,
        speaker_prefix=p_cfg.speaker_prefix,
        speaker_suffix=p_cfg.speaker_suffix,
    )
    after_s = alignment.create_diarized_text(
        word_strs,
        final_spks,
        speaker_prefix=p_cfg.speaker_prefix,
        speaker_suffix=p_cfg.speaker_suffix,
    )
    return types.DiarizedTranscript(
        utterance_id=utterance_id,
        words=d_words,
        hyp_text=hyp_text,
        hyp_spk=hyp_spk,
        hyp_spk_llm_raw=raw_tpst,
        hyp_spk_llm=lg_tpst,
        diarized_before_llm=before_s,
        diarized_after_llm=after_s,
        duration_sec=self.last_duration_sec,
        frame_probs=self.last_frame_probs,
        frame_dt=self.last_frame_dt,
        language=getattr(asr_engine, "last_detected_language", None),
        scd_events=list(scd_events),
    )
