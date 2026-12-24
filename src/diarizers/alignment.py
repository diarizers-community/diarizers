"""Word-speaker alignment, TPST, LG-TPST, and chunk reconciliation."""

from collections.abc import Generator, Sequence
import math
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import unicodedata

import numpy as np
from scipy import optimize

from diarizers import configs
from diarizers import types

PUNCTUATIONS = [",", ".", "_", "?", "!", "-", '"', "'"]
CJK_PUNCTUATIONS = [
    "\u3002", "\uff0c", "\uff01", "\uff1f", "\u3001", "\uff1b", "\uff1a",
    "\uff08", "\uff09", "\u3010", "\u3011", "\u300a", "\u300b", "\u300c",
    "\u300d", "\u300e", "\u300f", "\u3000", "\u30fb", "\u30a0",
]

_OPENING_PUNCT_CATS = ("Ps", "Pi")
_OPENING_NON_QUOTE_CHARS = frozenset("([{\u00bf\u00a1")
_OPENING_ASCII_CHARS = set("([{\"'¿¡")
_LEADING_APOS_RE = re.compile(
    r"^'(?:\d{2}s?|tis|twas|em|cause|til|bout|round)(?![a-zA-Z0-9])",
    re.IGNORECASE,
)
_DISPLAY_STRIP_EDGES = (
    "()[]{}:;\u201c\u201d\u2018\u2019\u2026\u00ab\u00bb"
    "\u00bf\u00a1\u061f\u060c\u061b\u2014\u2013"
)
_SPACED_INFIX_PUNCT = frozenset({"\u2014", "\u2013", "&", "/"})

_THOUGHT_BLOCK_RE = re.compile(r"(?s)<\|channel>thought.*?<channel\|>\s*")
_XML_THOUGHT_RE = re.compile(r"(?s)<thought>.*?</thought>\s*")
_CTRL_TOKEN_RE = re.compile(
    r"<(?:ctrl\d+|eos@[^>]+|sos@[^>]+|pf@[^>]+|\|turn|turn\||"
    r"start_of_turn|end_of_turn)>"
)


def is_non_space_script_char(ch: str) -> bool:
  """Returns whether a character belongs to a CJK or SEA non-space script."""
  if not ch or unicodedata.category(ch).startswith("P"):
    return False
  cp = ord(ch)
  return (
      0x4E00 <= cp <= 0x9FFF
      or 0x3400 <= cp <= 0x4DBF
      or 0x3040 <= cp <= 0x30FF
      or 0x31F0 <= cp <= 0x31FF
      or 0x0E00 <= cp <= 0x0E7F
      or 0x0E80 <= cp <= 0x0EFF
      or 0x1780 <= cp <= 0x17FF
      or 0x1000 <= cp <= 0x109F
      or cp == 0x30FC
  )


def strip_control_tokens(text: str) -> str:
  """Removes model thought blocks and control artifacts from LLM output."""
  if not text:
    return ""
  cleaned = _THOUGHT_BLOCK_RE.sub("", text)
  cleaned = _XML_THOUGHT_RE.sub("", cleaned)
  cleaned = _CTRL_TOKEN_RE.sub("", cleaned)
  for marker in ("<turn|>", "<end_of_turn>", "<eos>"):
    cleaned = cleaned.replace(marker, "")
  return cleaned


def tokenize_multilingual_text(text: str) -> List[str]:
  """Splits space-delimited words and individual CJK/SEA character units."""
  tokens: List[str] = []
  buf: List[str] = []
  for ch in text:
    if ch.isspace():
      if buf:
        tokens.append("".join(buf))
        buf.clear()
      continue
    cat = unicodedata.category(ch)
    if cat.startswith("M"):
      if buf:
        buf.append(ch)
      elif tokens:
        tokens[-1] += ch
      else:
        buf.append(ch)
    elif is_non_space_script_char(ch):
      if buf:
        tokens.append("".join(buf))
        buf.clear()
      tokens.append(ch)
    else:
      buf.append(ch)
  if buf:
    tokens.append("".join(buf))
  return tokens


def _count_speaker_runs(spks: Sequence[Union[str, int]]) -> int:
  """Counts contiguous speaker turns (runs) inside a sequence."""
  runs = 0
  prev: Optional[str] = None
  for s in spks:
    cur = str(s)
    if cur != prev:
      runs += 1
      prev = cur
  return runs


def _is_punct_only(text: str) -> bool:
  """Returns True when every character in ``text`` is Unicode punctuation."""
  return bool(text) and all(
      unicodedata.category(ch).startswith("P")
      or ch in PUNCTUATIONS
      or ch in CJK_PUNCTUATIONS
      for ch in text
  )


def _is_opening_punct_char(ch: str) -> bool:
  """Returns True when ``ch`` is an opening bracket or non-ASCII open quote."""
  return bool(ch) and (
      unicodedata.category(ch) in _OPENING_PUNCT_CATS
      or ch in _OPENING_NON_QUOTE_CHARS
  )


def _is_opening_punct(text: str) -> bool:
  """Returns True when ``text`` starts with an opening quote or bracket."""
  if not text:
    return False
  ch = text[0]
  return unicodedata.category(ch) in _OPENING_PUNCT_CATS or (
      ch in _OPENING_ASCII_CHARS
  )


def _normalize_single_token(token: str) -> str:
  """Normalizes one word/character token while preserving non-space scripts."""
  new_word = token.lower().strip()
  if not new_word or _is_punct_only(new_word):
    return ""
  for punc in PUNCTUATIONS:
    replaced = new_word.replace(punc, "")
    if len(replaced.split()) == 1:
      new_word = replaced
  for punc in CJK_PUNCTUATIONS:
    if punc in new_word:
      new_word = new_word.replace(punc, "")
  new_word = new_word.strip(_DISPLAY_STRIP_EDGES)
  if not new_word or _is_punct_only(new_word):
    return ""
  return new_word


class _PunctuationBuffer:
  """Tracks opening/closing quotes, brackets, and spaced infix punctuation."""

  def __init__(self) -> None:
    self.pending_prefix: str = ""
    self._open_ascii_quotes: Dict[str, bool] = {'"': False, "'": False}

  def feed(
      self,
      p_str: str,
      has_prev: bool,
      spaced: bool = True,
  ) -> Optional[str]:
    """Feeds standalone punct; returns suffix for previous word or None."""
    if not p_str:
      return None
    if spaced and p_str in _SPACED_INFIX_PUNCT:
      if has_prev:
        return " " + p_str
      self.pending_prefix += p_str + " "
      return None

    closing_parts: List[str] = []
    opening_parts: List[str] = []
    in_opening = False
    n = len(p_str)
    for idx, ch in enumerate(p_str):
      if ch in self._open_ascii_quotes:
        prev_is_close = idx > 0 and (
            unicodedata.category(p_str[idx - 1]) in ("Pe", "Pf")
            or p_str[idx - 1] in ".!?"
        )
        next_is_trail = (
            idx + 1 < n
            and not _is_opening_punct_char(p_str[idx + 1])
            and p_str[idx + 1] not in self._open_ascii_quotes
        )
        if self._open_ascii_quotes[ch]:
          is_opening_ch = False
          self._open_ascii_quotes[ch] = False
        elif prev_is_close or next_is_trail:
          # Unmatched closing ASCII quote paired with punct (e.g. '",', ')"').
          is_opening_ch = False
        else:
          is_opening_ch = True
          self._open_ascii_quotes[ch] = True
      else:
        is_opening_ch = _is_opening_punct_char(ch)

      if not in_opening and not is_opening_ch:
        closing_parts.append(ch)
      else:
        in_opening = True
        opening_parts.append(ch)

    if opening_parts:
      self.pending_prefix += "".join(opening_parts)
    if closing_parts:
      closing_str = "".join(closing_parts)
      if has_prev:
        return closing_str
      self.pending_prefix = closing_str + self.pending_prefix
    return None

  def consume_prefix(self) -> str:
    """Returns and clears any buffered opening punctuation prefix."""
    prefix = self.pending_prefix
    self.pending_prefix = ""
    return prefix

  def observe_token(self, token: str) -> None:
    """Updates inline ASCII quote parity from a non-punctuation token."""
    if not token or ('"' not in token and "'" not in token):
      return
    for piece in token.split():
      if '"' not in piece and "'" not in piece:
        continue
      first_alnum = next(
          (i for i, ch in enumerate(piece) if ch.isalnum()), len(piece)
      )
      last_alnum = next(
          (i for i in range(len(piece) - 1, -1, -1) if piece[i].isalnum()), -1
      )
      if last_alnum == -1:
        for q in self._open_ascii_quotes:
          if piece.count(q) % 2 == 1:
            self._open_ascii_quotes[q] = not self._open_ascii_quotes[q]
        continue
      for i, ch in enumerate(piece):
        if ch not in self._open_ascii_quotes:
          continue
        if i < first_alnum:
          if ch == "'" and _LEADING_APOS_RE.match(piece[i:]):
            continue
          self._open_ascii_quotes[ch] = True
        elif i > last_alnum:
          self._open_ascii_quotes[ch] = False


def tokenize_with_display(
    text: str,
    split_hyphens: bool = False,
) -> List[Tuple[str, str]]:
  """Tokenizes multilingual text into ``(normalized_word, display_word)``.

  Matches ``normalize_text`` on standard ASCII punctuation while dropping
  standalone punctuation tokens, stripping surrounding Unicode brackets,
  quotes, and inverted punctuation (e.g., ``()[]{}:;¿¡``) from normalized
  words, splitting CJK/SEA non-space scripts into character units, and
  attaching punctuation naturally onto adjacent ``display_word`` entries.
  """
  if not text or not text.strip():
    return []
  raw = re.sub(r"(?<=\w)-(?=\w)", " ", text) if split_hyphens else text
  # Split on whitespace first, then segment any non-space script runs inside
  # each whitespace-delimited piece so punctuation stays glued naturally.
  pairs: List[Tuple[str, str]] = []
  pbuf = _PunctuationBuffer()

  def _attach_punct(p_str: str, spaced: bool = True) -> None:
    suffix = pbuf.feed(p_str, has_prev=bool(pairs), spaced=spaced)
    if suffix is not None and pairs:
      p_norm, p_disp = pairs[-1]
      pairs[-1] = (p_norm, p_disp + suffix)

  for piece in raw.split():
    has_non_space = any(
        is_non_space_script_char(ch)
        and not unicodedata.category(ch).startswith("M")
        for ch in piece
    )
    if not has_non_space:
      norm = _normalize_single_token(piece)
      if not norm:
        _attach_punct(piece, spaced=True)
        continue
      prefix = pbuf.consume_prefix()
      pbuf.observe_token(piece)
      disp = prefix + piece if prefix else piece
      pairs.append((norm, disp))
      continue

    # Piece contains CJK/SEA characters (possibly mixed with Latin/punct).
    buf: List[str] = []

    def _flush_latin_buf() -> None:
      if not buf:
        return
      seg = "".join(buf)
      buf.clear()
      norm_s = _normalize_single_token(seg)
      if not norm_s:
        _attach_punct(seg, spaced=False)
        return
      prefix_s = pbuf.consume_prefix()
      pbuf.observe_token(seg)
      disp_s = prefix_s + seg if prefix_s else seg
      pairs.append((norm_s, disp_s))

    for ch in piece:
      cat = unicodedata.category(ch)
      if cat.startswith("M"):
        if buf:
          buf.append(ch)
        elif pairs:
          p_norm, p_disp = pairs[-1]
          pairs[-1] = (p_norm + ch, p_disp + ch)
        else:
          pbuf.pending_prefix += ch
      elif is_non_space_script_char(ch):
        _flush_latin_buf()
        prefix_c = pbuf.consume_prefix()
        disp_c = prefix_c + ch if prefix_c else ch
        pairs.append((ch.lower(), disp_c))
      elif cat.startswith("P") or ch in CJK_PUNCTUATIONS:
        if buf:
          is_open_delim = _is_opening_punct_char(ch) or (
              ch == '"'
              and (buf.count('"') % 2 == 1) == pbuf._open_ascii_quotes['"']
          )
          # Keep ASCII apostrophe/hyphen/closing punct inside Latin buffer
          # unless it is CJK/non-ASCII punct or an opening delimiter.
          if ch in CJK_PUNCTUATIONS or ord(ch) > 127 or is_open_delim:
            _flush_latin_buf()
            _attach_punct(ch, spaced=False)
          else:
            buf.append(ch)
        else:
          _attach_punct(ch, spaced=False)
      else:
        buf.append(ch)
    _flush_latin_buf()

  leftover = pbuf.consume_prefix()
  if leftover and pairs:
    p_norm, p_disp = pairs[-1]
    pairs[-1] = (p_norm, p_disp + leftover)
  return pairs


join_display_words = types.join_display_words


def normalize_text(text: str) -> str:
  """Normalizes text to lowercase and strips standard punctuation."""
  text_lower = text.lower().strip()
  words = text_lower.split()
  new_words: List[str] = []
  for word in words:
    new_word = word
    for punc in PUNCTUATIONS:
      replaced = new_word.replace(punc, "")
      if len(replaced.split()) == 1:
        new_word = replaced
    for punc in CJK_PUNCTUATIONS:
      if punc in new_word:
        new_word = new_word.replace(punc, "")
    if new_word:
      new_words.append(new_word)
  return " ".join(new_words)


def speakers_transform(speakers: Sequence[Union[str, int]]) -> List[str]:
  """Re-indexes speaker labels into 1, 2, ... by order of first appearance."""
  spk_map: Dict[str, int] = {}
  idx = 0
  transformed: List[str] = []
  for spk in speakers:
    key = str(spk).strip()
    if key not in spk_map:
      idx += 1
      spk_map[key] = idx
    transformed.append(str(spk_map[key]))
  return transformed


def _extract_word_bounds(
    item: Union[types.WordSegment, Dict[str, Any]],
) -> Tuple[float, float]:
  """Extracts (start, end) seconds from a WordSegment or dict."""
  if isinstance(item, types.WordSegment):
    return float(item.start), float(item.end)
  if "timestamp" in item and isinstance(item["timestamp"], (tuple, list)):
    ts = item["timestamp"]
    s = float(ts[0]) if ts[0] is not None else 0.0
    e = float(ts[1]) if len(ts) > 1 and ts[1] is not None else s + 0.1
    return s, e
  raw_s = item.get("start")
  raw_e = item.get("end")
  s = float(raw_s) if raw_s is not None else 0.0
  e = float(raw_e) if raw_e is not None else s
  return s, e


def _extract_turn_bounds(
    item: Union[types.SpeakerTurn, Dict[str, Any]],
) -> Tuple[float, float, str]:
  """Extracts (start, end, speaker) from a SpeakerTurn or dict."""
  if isinstance(item, types.SpeakerTurn):
    spk_s = str(item.speaker).strip()
    return float(item.start), float(item.end), spk_s or "1"
  if "segment" in item and isinstance(item["segment"], dict):
    seg = item["segment"]
    raw_spk = item.get("speaker")
    spk_s = str(raw_spk).strip() if raw_spk is not None else ""
    raw_s = seg.get("start")
    raw_e = seg.get("end")
    s = float(raw_s) if raw_s is not None else 0.0
    e = float(raw_e) if raw_e is not None else s
    return s, e, spk_s or "1"
  raw_spk = item.get("speaker")
  spk_s = str(raw_spk).strip() if raw_spk is not None else ""
  raw_s = item.get("start")
  raw_e = item.get("end")
  s = float(raw_s) if raw_s is not None else 0.0
  e = float(raw_e) if raw_e is not None else s
  return s, e, spk_s or "1"


def assign_speakers(
    asr_words: Sequence[Union[types.WordSegment, Dict[str, Any]]],
    diar_segments: Sequence[Union[types.SpeakerTurn, Dict[str, Any]]],
    normalize_speaker_ids: bool = True,
) -> List[str]:
  """Assigns each ASR word to a speaker via max overlap and unsigned gap."""
  if not asr_words:
    return []
  if not diar_segments:
    return ["1"] * len(asr_words)

  parsed_turns = [_extract_turn_bounds(seg) for seg in diar_segments]
  assigned_speakers: List[str] = []

  for w in asr_words:
    ws, we = _extract_word_bounds(w)
    if we < ws:
      we = ws

    best_spk = ""
    best_overlap = 0.0
    for ss, se, spk in parsed_turns:
      overlap = min(we, se) - max(ws, ss)
      if overlap > best_overlap:
        best_overlap = overlap
        best_spk = spk

    if not best_spk:
      min_gap = float("inf")
      mid = 0.5 * (ws + we)
      for ss, se, spk in parsed_turns:
        gap = min(abs(mid - ss), abs(mid - se))
        if gap < min_gap:
          min_gap = gap
          best_spk = spk

    assigned_speakers.append(best_spk if best_spk else "1")

  if normalize_speaker_ids:
    return speakers_transform(assigned_speakers)
  return assigned_speakers


def assign_speakers_from_probs_with_map(
    asr_words: Sequence[Union[types.WordSegment, Dict[str, Any]]],
    frame_probs: np.ndarray,
    frame_dt: float,
    normalize_speaker_ids: bool = True,
    min_active_prob: float = 0.05,
) -> Tuple[List[str], Dict[str, int]]:
  """Assigns ASR words via soft frame probs and returns label->column map."""
  if not asr_words:
    return [], {}
  probs = np.asarray(frame_probs, dtype=np.float32)
  if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] == 0:
    return ["1"] * len(asr_words), {"1": 0}
  if probs.shape[1] == 1:
    return ["1"] * len(asr_words), {"1": 0}

  total_frames = probs.shape[0]
  active_idx = np.where(probs.max(axis=1) > min_active_prob)[0]
  raw_cols: List[int] = []
  last_col = 0
  for w in asr_words:
    ws, we = _extract_word_bounds(w)
    if we < ws:
      we = ws
    f0 = max(0, min(total_frames - 1, int(math.floor(ws / frame_dt))))
    f1 = max(f0 + 1, min(total_frames, int(math.ceil(we / frame_dt))))
    mass = probs[f0:f1].sum(axis=0)
    if float(mass.max()) > min_active_prob:
      last_col = int(np.argmax(mass))
      raw_cols.append(last_col)
    elif active_idx.size > 0:
      mid_f = 0.5 * (ws + we) / frame_dt
      pos = int(np.searchsorted(active_idx, mid_f))
      cands: List[int] = []
      if pos > 0:
        cands.append(int(active_idx[pos - 1]))
      if pos < len(active_idx):
        cands.append(int(active_idx[pos]))
      best_f = min(cands, key=lambda ff: abs(ff - mid_f))
      last_col = int(np.argmax(probs[best_f]))
      raw_cols.append(last_col)
    else:
      raw_cols.append(last_col)

  raw_strs = [str(c + 1) for c in raw_cols]
  if not normalize_speaker_ids:
    col_map = {str(k + 1): k for k in range(probs.shape[1])}
    return raw_strs, col_map

  norm_strs = speakers_transform(raw_strs)
  spk_to_col: Dict[str, int] = {}
  for norm_lbl, col_idx in zip(norm_strs, raw_cols):
    if norm_lbl not in spk_to_col:
      spk_to_col[norm_lbl] = col_idx
  return norm_strs, spk_to_col


def assign_speakers_from_probs(
    asr_words: Sequence[Union[types.WordSegment, Dict[str, Any]]],
    frame_probs: np.ndarray,
    frame_dt: float,
    normalize_speaker_ids: bool = True,
    min_active_prob: float = 0.05,
) -> List[str]:
  """Assigns each ASR word by integrating continuous soft frame probs."""
  spks, _ = assign_speakers_from_probs_with_map(
      asr_words,
      frame_probs,
      frame_dt=frame_dt,
      normalize_speaker_ids=normalize_speaker_ids,
      min_active_prob=min_active_prob,
  )
  return spks


def build_col_to_speaker_map(
    num_cols: int,
    speaker_to_col: Optional[Dict[str, int]] = None,
) -> Dict[int, str]:
  """Builds a collision-free column-index -> speaker-label mapping."""
  n_k = max(0, int(num_cols))
  if not speaker_to_col:
    return {k: str(k + 1) for k in range(n_k)}
  col_to_spk: Dict[int, str] = {}
  for spk_lbl, col_idx in speaker_to_col.items():
    c_i = int(col_idx)
    if 0 <= c_i < n_k and c_i not in col_to_spk:
      col_to_spk[c_i] = str(spk_lbl)
  used_labels = set(col_to_spk.values())
  next_id = (
      max((int(lbl) for lbl in used_labels if lbl.isdigit()), default=0) + 1
  )
  for c_i in range(n_k):
    if c_i not in col_to_spk:
      while str(next_id) in used_labels:
        next_id += 1
      col_to_spk[c_i] = str(next_id)
      used_labels.add(str(next_id))
      next_id += 1
  return col_to_spk


def compute_word_speaker_confidence(
    asr_words: Sequence[Union[types.WordSegment, Dict[str, Any]]],
    frame_probs: np.ndarray,
    frame_dt: float,
    speaker_to_col: Optional[Dict[str, int]] = None,
    min_active_prob: float = 0.05,
) -> List[Dict[str, Any]]:
  """Computes per-word acoustic speaker confidence and Top-2 candidates.

  For each word interval ``[start, end]``, integrates soft Stage 2 frame
  probabilities and returns:
    - ``confidence``: normalized posterior share of the top-1 speaker in [0, 1]
    - ``margin``: mean frame probability gap ``p_top1 - p_top2``
    - ``second_best_speaker``: mapped speaker label of runner-up (or ``None``)
    - ``second_best_confidence``: normalized posterior share of runner-up
  """
  if not asr_words:
    return []
  probs = np.asarray(frame_probs, dtype=np.float32)
  if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] == 0:
    return [
        {
            "confidence": 1.0,
            "margin": 1.0,
            "second_best_speaker": None,
            "second_best_confidence": None,
        }
        for _ in asr_words
    ]

  total_frames, n_k = probs.shape
  col_to_spk = build_col_to_speaker_map(n_k, speaker_to_col)

  dt = max(1e-6, float(frame_dt))
  active_idx = np.where(probs.max(axis=1) > min_active_prob)[0]
  results: List[Dict[str, Any]] = []
  for w in asr_words:
    ws, we = _extract_word_bounds(w)
    if we < ws:
      we = ws
    f0 = max(0, min(total_frames - 1, int(math.floor(ws / dt))))
    f1 = max(f0 + 1, min(total_frames, int(math.ceil(we / dt))))
    seg = probs[f0:f1]
    mean_p = seg.mean(axis=0)
    if float(mean_p.max()) <= min_active_prob and active_idx.size > 0:
      mid_f = 0.5 * (ws + we) / dt
      pos = int(np.searchsorted(active_idx, mid_f))
      cands: List[int] = []
      if pos > 0:
        cands.append(int(active_idx[pos - 1]))
      if pos < len(active_idx):
        cands.append(int(active_idx[pos]))
      best_f = min(cands, key=lambda ff: abs(ff - mid_f))
      mean_p = probs[best_f]

    total_mass = float(np.sum(np.maximum(mean_p, 0.0)))
    if n_k == 1 or total_mass <= 1e-8:
      results.append({
          "confidence": 1.0 if n_k == 1 else 0.0,
          "margin": float(mean_p[0]) if n_k == 1 else 0.0,
          "second_best_speaker": None,
          "second_best_confidence": None,
      })
      continue

    order = np.argsort(-mean_p)
    c1 = int(order[0])
    c2 = int(order[1])
    p1 = float(max(0.0, mean_p[c1]))
    p2 = float(max(0.0, mean_p[c2]))
    conf1 = p1 / total_mass
    conf2 = p2 / total_mass
    spk2 = col_to_spk[c2] if p2 > 1e-4 else None
    results.append({
        "confidence": round(conf1, 4),
        "margin": round(p1 - p2, 4),
        "second_best_speaker": spk2,
        "second_best_confidence": round(conf2, 4) if spk2 is not None else None,
    })
  return results


def fuse_frame_probs_with_llm(
    frame_probs: np.ndarray,
    frame_dt: float,
    words: Sequence[
        Union[types.WordSegment, types.DiarizedWord, Dict[str, Any]]
    ],
    acoustic_spks: Sequence[str],
    llm_spks: Sequence[str],
    speaker_to_col: Dict[str, int],
    merge_swap_gap: float = 0.35,
    pad_sec: float = 0.0,
    blend_alpha: float = 1.0,
    active_thresh: float = 0.25,
    max_margin: float = 0.50,
) -> np.ndarray:
  """Injects margin-gated Stage 4 LLM edits into Stage 2 `(T, K)` probs.

  Groups contiguous words where DiarizationLM changed `old_spk -> new_spk`
  (merging gaps `<= merge_swap_gap`) and transfers probability mass on active
  frames where the acoustic confidence margin `p_old - p_new <= max_margin`.
  High-confidence acoustic frames and overlapping speech remain preserved.
  """
  p = np.array(frame_probs, dtype=np.float32, copy=True)
  if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] <= 1:
    return p
  t_len, n_k = p.shape
  n_w = len(words)
  if n_w == 0 or len(acoustic_spks) != n_w or len(llm_spks) != n_w:
    return p

  spans: List[Tuple[float, float, int, int]] = []
  cur_s = 0.0
  cur_e = 0.0
  cur_old = -1
  cur_new = -1
  has_cur = False

  for w, a_s, l_s in zip(words, acoustic_spks, llm_spks):
    a_k = str(a_s)
    l_k = str(l_s)
    if (
        a_k == l_k
        or a_k not in speaker_to_col
        or l_k not in speaker_to_col
    ):
      if has_cur:
        spans.append((cur_s, cur_e, cur_old, cur_new))
        has_cur = False
      continue
    c_old = int(speaker_to_col[a_k])
    c_new = int(speaker_to_col[l_k])
    if c_old >= n_k or c_new >= n_k or c_old == c_new or c_old < 0 or c_new < 0:
      if has_cur:
        spans.append((cur_s, cur_e, cur_old, cur_new))
        has_cur = False
      continue
    if isinstance(w, (types.WordSegment, types.DiarizedWord)):
      ws, we = float(w.start), float(w.end)
    else:
      ws, we = _extract_word_bounds(w)
    if (
        has_cur
        and cur_old == c_old
        and cur_new == c_new
        and (ws - cur_e) <= merge_swap_gap
    ):
      cur_e = max(cur_e, we)
    else:
      if has_cur:
        spans.append((cur_s, cur_e, cur_old, cur_new))
      cur_s, cur_e, cur_old, cur_new = ws, we, c_old, c_new
      has_cur = True
  if has_cur:
    spans.append((cur_s, cur_e, cur_old, cur_new))

  dt = max(1e-6, float(frame_dt))
  for ws, we, c_old, c_new in spans:
    f0 = max(0, int(math.floor(max(0.0, ws - pad_sec) / dt)))
    f1 = min(t_len, max(f0 + 1, int(math.ceil((we + pad_sec) / dt))))
    seg = p[f0:f1]
    margin = seg[:, c_old] - seg[:, c_new]
    act = (seg[:, c_old] >= active_thresh) & (margin <= max_margin)
    if not np.any(act):
      continue
    old_v = seg[act, c_old].copy()
    new_v = seg[act, c_new].copy()
    target_new = np.maximum(new_v, old_v)
    target_old = np.minimum(new_v, old_v)
    if blend_alpha >= 0.999:
      seg[act, c_new] = target_new
      seg[act, c_old] = target_old
    else:
      seg[act, c_new] = (1.0 - blend_alpha) * new_v + blend_alpha * target_new
      seg[act, c_old] = (1.0 - blend_alpha) * old_v + blend_alpha * target_old
  return p


def create_diarized_text(
    word_labels: Sequence[str],
    speaker_labels: Sequence[Union[str, int]],
    speaker_prefix: str = configs.SPEAKER_PREFIX,
    speaker_suffix: str = configs.SPEAKER_SUFFIX,
    use_new_line: bool = False,
) -> str:
  """Formats words with speaker boundary tags on speaker changes."""
  output: List[str] = []
  previous_speaker: Optional[str] = None
  for word, spk in zip(word_labels, speaker_labels):
    spk_str = str(spk)
    if spk_str != previous_speaker:
      if previous_speaker is not None and use_new_line:
        output.append("\n")
      output.append(f"{speaker_prefix}{spk_str}{speaker_suffix}")
    output.append(word)
    previous_speaker = spk_str
  return " ".join(output)


def extract_text_and_spk(
    diarized_text: str,
    speaker_prefix: str = configs.SPEAKER_PREFIX,
    speaker_suffix: str = configs.SPEAKER_SUFFIX,
    max_speaker_id: int = 50,
) -> Tuple[str, str]:
  """Extracts plain word sequence and speaker sequence from diarized text."""
  if not diarized_text:
    return "", ""
  spk = "1"
  previous_spk = "1"
  result_text: List[str] = []
  result_spk: List[str] = []

  def _update_spk(extracted: str) -> None:
    nonlocal spk, previous_spk
    try:
      spk_int = int(extracted.strip())
      if 1 <= spk_int <= max_speaker_id:
        spk = str(spk_int)
        previous_spk = spk
      else:
        spk = previous_spk
    except ValueError:
      spk = previous_spk

  def _append_token(tok: str, cur_spk: str) -> None:
    if not tok or _is_punct_only(tok):
      return
    if any(is_non_space_script_char(ch) for ch in tok):
      for nw, _ in tokenize_with_display(tok):
        result_text.append(nw)
        result_spk.append(cur_spk)
    elif _normalize_single_token(tok):
      result_text.append(tok)
      result_spk.append(cur_spk)

  def _process_plain_segment(segment: str) -> None:
    for word in segment.split():
      if speaker_prefix and speaker_prefix in word:
        pref_idx = word.find(speaker_prefix)
        if pref_idx > 0:
          _append_token(word[:pref_idx], spk)
        rest = word[pref_idx:]
        if speaker_suffix:
          suf_pos = rest.find(speaker_suffix, len(speaker_prefix))
          if suf_pos != -1:
            extracted = rest[len(speaker_prefix):suf_pos]
            trailing = rest[suf_pos + len(speaker_suffix):]
          else:
            extracted = rest[len(speaker_prefix):]
            trailing = ""
        else:
          extracted = rest[len(speaker_prefix):]
          trailing = ""
        _update_spk(extracted)
        if trailing:
          _append_token(trailing, spk)
      else:
        _append_token(word, spk)

  if speaker_prefix and speaker_suffix:
    esc_pref = re.escape(speaker_prefix)
    esc_suf = re.escape(speaker_suffix)
    non_pref = r"(?:(?!" + esc_pref + r")\S)"
    tag_re = re.compile(
        esc_pref
        + r"(\s*(?:[Ss][Pp][Ee][Aa][Kk][Ee][Rr]\s+"
        + non_pref
        + r"+|"
        + non_pref
        + r"*?))"
        + esc_suf
    )
    pos = 0
    for match in tag_re.finditer(diarized_text):
      if match.start() > pos:
        _process_plain_segment(diarized_text[pos:match.start()])
      _update_spk(match.group(1))
      pos = match.end()
    if pos < len(diarized_text):
      _process_plain_segment(diarized_text[pos:])
  else:
    _process_plain_segment(diarized_text)

  return " ".join(result_text), " ".join(result_spk)


def _dp_levenshtein(
    words1: Sequence[str], words2: Sequence[str]
) -> Tuple[int, List[Tuple[int, int]]]:
  """Exact dynamic-programming word-level Levenshtein alignment."""
  n, m = len(words1), len(words2)
  if n == 0 and m == 0:
    return 0, []
  if n == 0:
    return m, [(-1, j) for j in range(m)]
  if m == 0:
    return n, [(i, -1) for i in range(n)]

  bp = np.zeros((n + 1, m + 1), dtype=np.uint8)
  bp[0, 1:] = 1
  bp[1:, 0] = 2

  prev_row = np.arange(m + 1, dtype=np.int32)
  curr_row = np.zeros(m + 1, dtype=np.int32)

  for i in range(1, n + 1):
    w1 = words1[i - 1]
    curr_row[0] = i
    for j in range(1, m + 1):
      cost = 0 if w1 == words2[j - 1] else 1
      diag = prev_row[j - 1] + cost
      del_c = prev_row[j] + 1
      ins_c = curr_row[j - 1] + 1
      if diag <= ins_c and diag <= del_c:
        curr_row[j] = diag
        bp[i, j] = 0
      elif ins_c <= del_c:
        curr_row[j] = ins_c
        bp[i, j] = 1
      else:
        curr_row[j] = del_c
        bp[i, j] = 2
    prev_row[:] = curr_row[:]

  dist = int(prev_row[m])
  i, j = n, m
  align: List[Tuple[int, int]] = []
  while i > 0 or j > 0:
    code = int(bp[i, j])
    if i > 0 and j > 0 and code == 0:
      align.append((i - 1, j - 1))
      i -= 1
      j -= 1
    elif j > 0 and (i == 0 or code == 1):
      align.append((-1, j - 1))
      j -= 1
    else:
      align.append((i - 1, -1))
      i -= 1

  align.reverse()
  return dist, align


def levenshtein_distance(
    words1: Sequence[str], words2: Sequence[str]
) -> int:
  """Computes exact word-level Levenshtein distance via Myers bit-parallel."""
  if not words1:
    return len(words2)
  if not words2:
    return len(words1)
  if len(words1) > len(words2):
    words1, words2 = words2, words1
  n = len(words1)
  peq: Dict[str, int] = {}
  for i, w in enumerate(words1):
    peq[w] = peq.get(w, 0) | (1 << i)
  mask = (1 << n) - 1
  pv = mask
  mv = 0
  score = n
  high_bit = 1 << (n - 1)
  for w in words2:
    eq = peq.get(w, 0)
    xv = eq | mv
    xh = (((eq & pv) + pv) ^ pv) | eq
    ph = mv | (~(xh | pv) & mask)
    mh = pv & xh
    if ph & high_bit:
      score += 1
    elif mh & high_bit:
      score -= 1
    ph = ((ph << 1) | 1) & mask
    mh = (mh << 1) & mask
    pv = mh | (~(xv | ph) & mask)
    mv = ph & xv
  return score


def levenshtein_with_edits(
    str1: str, str2: str
) -> Tuple[int, List[Tuple[int, int]]]:
  """Computes exact word-level Levenshtein distance and alignment pairs."""
  words1 = str1.split()
  words2 = str2.split()
  n, m = len(words1), len(words2)
  if n == 0 and m == 0:
    return 0, []
  if n == 0:
    return m, [(-1, j) for j in range(m)]
  if m == 0:
    return n, [(i, -1) for i in range(n)]

  peq: Dict[str, int] = {}
  for i, w in enumerate(words1):
    peq[w] = peq.get(w, 0) | (1 << i)

  mask = (1 << n) - 1
  mask_n1 = (1 << (n + 1)) - 1
  pv = mask
  mv = 0
  score = n
  high_bit = 1 << (n - 1)

  pv_hist = [pv]
  mv_hist = [mv]
  ph_hist = [0]
  mh_hist = [0]

  for w in words2:
    eq = peq.get(w, 0)
    xv = eq | mv
    xh = (((eq & pv) + pv) ^ pv) | eq
    ph = mv | (~(xh | pv) & mask)
    mh = pv & xh
    if ph & high_bit:
      score += 1
    elif mh & high_bit:
      score -= 1
    ph_shifted = ((ph << 1) | 1) & mask_n1
    mh_shifted = (mh << 1) & mask_n1
    pv = mh_shifted | (~(xv | ph_shifted) & mask)
    mv = ph_shifted & xv
    pv_hist.append(pv)
    mv_hist.append(mv)
    ph_hist.append(ph_shifted)
    mh_hist.append(mh_shifted)

  align: List[Tuple[int, int]] = []
  i, j = n, m
  while i > 0 or j > 0:
    if i > 0 and j > 0:
      dv = ((pv_hist[j] >> (i - 1)) & 1) - ((mv_hist[j] >> (i - 1)) & 1)
      dh = ((ph_hist[j] >> (i - 1)) & 1) - ((mh_hist[j] >> (i - 1)) & 1)
      cost = 0 if words1[i - 1] == words2[j - 1] else 1
      if dv + dh == cost:
        align.append((i - 1, j - 1))
        i -= 1
        j -= 1
        continue
    if j > 0 and ((ph_hist[j] >> i) & 1):
      align.append((-1, j - 1))
      j -= 1
    else:
      align.append((i - 1, -1))
      i -= 1

  align.reverse()
  return score, align


def get_oracle_speakers(
    hyp_spk: Sequence[int],
    hyp_spk_align: Sequence[int],
    ref_spk_align: Sequence[int],
) -> List[int]:
  """Aligns hypothesis speaker IDs to reference speaker IDs via Hungarian."""
  if not hyp_spk:
    return []
  if not hyp_spk_align or not ref_spk_align:
    return list(hyp_spk)

  max_spk = max(max(hyp_spk), max(hyp_spk_align), max(ref_spk_align))
  cost_matrix = np.zeros((max_spk, max_spk), dtype=np.int64)
  for h_s, r_s in zip(hyp_spk_align, ref_spk_align):
    if 1 <= h_s <= max_spk and 1 <= r_s <= max_spk:
      cost_matrix[h_s - 1, r_s - 1] += 1

  row_ind, col_ind = optimize.linear_sum_assignment(cost_matrix, maximize=True)
  mapping = {int(r) + 1: int(c) + 1 for r, c in zip(row_ind, col_ind)}
  return [mapping.get(int(s), int(s)) for s in hyp_spk]


def transcript_preserving_speaker_transfer(
    src_text: str,
    src_spk: str,
    tgt_text: str,
    tgt_spk: str,
) -> str:
  """Transfers speakers from src onto tgt words without modifying tgt_text."""
  tgt_words = normalize_text(tgt_text).split()
  tgt_spks = tgt_spk.split()
  if len(tgt_words) != len(tgt_spks):
    tgt_words = tgt_text.split()
  if not tgt_spks:
    return ""

  src_words = normalize_text(src_text).split()
  src_spks = src_spk.split()
  if len(src_words) != len(src_spks):
    src_words = src_text.split()
  if not src_words or len(src_words) != len(src_spks):
    return " ".join(tgt_spks)

  _, align = levenshtein_with_edits(" ".join(tgt_words), " ".join(src_words))
  matched_src: List[int] = []
  matched_tgt: List[int] = []
  for t_idx, s_idx in align:
    if (
        t_idx != -1
        and s_idx != -1
        and t_idx < len(tgt_spks)
        and s_idx < len(src_spks)
    ):
      try:
        matched_src.append(int(src_spks[s_idx]))
        matched_tgt.append(int(tgt_spks[t_idx]))
      except ValueError:
        pass

  try:
    src_int = [int(x) for x in src_spks]
    if matched_src and matched_tgt:
      mapped_src = [
          str(x) for x in get_oracle_speakers(src_int, matched_src, matched_tgt)
      ]
    else:
      mapped_src = list(src_spks)
  except ValueError:
    mapped_src = list(src_spks)

  transferred = list(tgt_spks)
  last_valid_spk = mapped_src[0]

  for t_idx, s_idx in align:
    if s_idx != -1 and s_idx < len(mapped_src):
      last_valid_spk = mapped_src[s_idx]
    if t_idx != -1 and t_idx < len(transferred):
      if s_idx != -1 and s_idx < len(mapped_src):
        transferred[t_idx] = mapped_src[s_idx]
      else:
        transferred[t_idx] = (
            tgt_spks[t_idx] if tgt_spks[t_idx] else last_valid_spk
        )

  return " ".join(transferred)


def apply_locality_gated_speaker_transfer(
    hyp_spks: Sequence[str],
    llm_spks: Sequence[str],
    max_local_span_words: int = 5,
    max_ghost_cluster_words: int = 15,
    max_two_spk_span_words: int = 15,
) -> List[str]:
  """Applies Locality-Gated TPST (LG-TPST) to preserve monologue speakers."""
  n = len(hyp_spks)
  if n == 0 or len(llm_spks) != n:
    return list(hyp_spks)

  hyp_int = [int(x) for x in speakers_transform(hyp_spks)]
  llm_raw_int = [int(x) for x in speakers_transform(llm_spks)]

  # Align llm_raw_int to hyp_int coordinate space via Hungarian matching
  aligned_llm_int = get_oracle_speakers(llm_raw_int, llm_raw_int, hyp_int)

  spk_counts: Dict[int, int] = {}
  for s in hyp_int:
    spk_counts[s] = spk_counts.get(s, 0) + 1

  num_spks = len(spk_counts)
  min_major = max(5, int(n * 0.005))
  ghost_thresh = (
      min(max_ghost_cluster_words, max(2, int(n * 0.01)))
      if num_spks >= 3
      else 0
  )
  major_spks = {
      s for s, c in spk_counts.items() if c >= min_major and c > ghost_thresh
  }
  if not major_spks:
    major_spks = {s for s, c in spk_counts.items() if c > ghost_thresh}
  ghost_spks = {s for s, c in spk_counts.items() if c <= ghost_thresh}

  # Step 1: Gate contiguous modification spans (5 words for >=3 spks, 15 for 2)
  span_limit = (
      max_local_span_words
      if num_spks >= 3
      else max(max_local_span_words, max_two_spk_span_words)
  )
  result_int = list(hyp_int)
  i = 0
  while i < n:
    if aligned_llm_int[i] == hyp_int[i]:
      i += 1
      continue
    j = i
    while j < n and aligned_llm_int[j] != hyp_int[j]:
      j += 1
    span_len = j - i
    if span_len <= span_limit:
      for k in range(i, j):
        if num_spks <= 2 or not major_spks or aligned_llm_int[k] in major_spks:
          result_int[k] = aligned_llm_int[k]
    i = j

  # Step 2: Absorb tiny ghost speaker clusters in >=3 speaker conversations
  if ghost_spks and num_spks >= 3 and len(major_spks) >= 2:
    for idx in range(n):
      if result_int[idx] in ghost_spks:
        if aligned_llm_int[idx] in major_spks:
          result_int[idx] = aligned_llm_int[idx]
        else:
          for offset in range(1, n):
            if idx - offset >= 0 and result_int[idx - offset] in major_spks:
              result_int[idx] = result_int[idx - offset]
              break
            if idx + offset < n and result_int[idx + offset] in major_spks:
              result_int[idx] = result_int[idx + offset]
              break

  return speakers_transform(result_int)


def locality_gated_speaker_transfer(
    hyp_text: Union[str, Sequence[str]] = "",
    hyp_spk: Union[str, Sequence[str]] = "",
    llm_text: Optional[str] = None,
    llm_spk: Optional[str] = None,
    max_local_span_words: int = 5,
    max_ghost_cluster_words: int = 15,
    max_two_spk_span_words: int = 15,
) -> str:
  """Transfers speakers from LLM output onto hyp_text with LG-TPST gating."""
  if llm_text is None and llm_spk is None:
    # Called as locality_gated_speaker_transfer(hyp_spks, llm_spks)
    h_seq = (
        hyp_text.split() if isinstance(hyp_text, str) else list(hyp_text)
    )
    l_seq = (
        hyp_spk.split() if isinstance(hyp_spk, str) else list(hyp_spk)
    )
    gated = apply_locality_gated_speaker_transfer(
        h_seq,
        l_seq,
        max_local_span_words=max_local_span_words,
        max_ghost_cluster_words=max_ghost_cluster_words,
        max_two_spk_span_words=max_two_spk_span_words,
    )
    return " ".join(gated)

  h_text_str = (
      hyp_text if isinstance(hyp_text, str) else " ".join(hyp_text)
  )
  h_spk_str = hyp_spk if isinstance(hyp_spk, str) else " ".join(hyp_spk)
  l_text_str = llm_text or h_text_str
  l_spk_str = llm_spk or h_spk_str

  tpst_spk_str = transcript_preserving_speaker_transfer(
      src_text=l_text_str,
      src_spk=l_spk_str,
      tgt_text=h_text_str,
      tgt_spk=h_spk_str,
  )
  gated = apply_locality_gated_speaker_transfer(
      h_spk_str.split(),
      tpst_spk_str.split(),
      max_local_span_words=max_local_span_words,
      max_ghost_cluster_words=max_ghost_cluster_words,
      max_two_spk_span_words=max_two_spk_span_words,
  )
  return " ".join(gated)


tpst_align = transcript_preserving_speaker_transfer


class UtteranceChunker:
  """Splits utterances into length-constrained chunks in linear O(N) time."""

  def __init__(
      self,
      max_input_length: int = configs.EMIT_INPUT_LENGTH,
      max_target_length: int = configs.EMIT_TARGET_LENGTH,
      prompt_prefix: str = configs.PROMPT_PREFIX,
      prompt_suffix: str = configs.PROMPT_SUFFIX,
      completion_suffix: str = configs.COMPLETION_SUFFIX,
      speaker_prefix: str = configs.SPEAKER_PREFIX,
      speaker_suffix: str = configs.SPEAKER_SUFFIX,
      overlap_words: int = 0,
      use_byte_budget: bool = False,
  ):
    self.max_input_length = max_input_length
    self.max_target_length = max_target_length
    self.prompt_prefix = prompt_prefix
    self.prompt_suffix = prompt_suffix
    self.completion_suffix = completion_suffix
    self.speaker_prefix = speaker_prefix
    self.speaker_suffix = speaker_suffix
    self.overlap_words = max(0, int(overlap_words))
    self.use_byte_budget = bool(use_byte_budget)

  def _unit_len(self, text: str) -> int:
    if self.use_byte_budget:
      return len(text.encode("utf-8"))
    return len(text)

  def chunk_utterance_fields(
      self,
      words: Sequence[str],
      input_spks: Sequence[str],
      target_spks: Optional[Sequence[str]] = None,
      utt_id: str = "utt",
  ) -> Generator[Dict[str, Any], None, None]:
    """Yields prompt/target chunk dicts for word and speaker sequences."""
    total_words = len(words)
    if total_words == 0 or len(input_spks) != total_words:
      return

    has_target = target_spks is not None and len(target_spks) == total_words
    prompt_overhead = (
        self._unit_len(self.prompt_prefix) + self._unit_len(self.prompt_suffix)
    )
    completion_overhead = self._unit_len(self.completion_suffix)

    start_idx = 0
    seg_idx = 0
    while start_idx < total_words:
      end_idx = start_idx
      running_in_len = prompt_overhead
      running_tgt_len = completion_overhead
      prev_in_spk: Optional[str] = None
      prev_tgt_spk: Optional[str] = None

      while end_idx < total_words:
        w_len = (
            self._unit_len(words[end_idx]) + (1 if end_idx > start_idx else 0)
        )
        curr_in_spk = str(input_spks[end_idx])
        in_spk_cost = (
            self._unit_len(self.speaker_prefix)
            + self._unit_len(curr_in_spk)
            + self._unit_len(self.speaker_suffix)
            + (1 if end_idx > start_idx else 0)
            if curr_in_spk != prev_in_spk
            else 0
        )
        new_in_len = running_in_len + w_len + in_spk_cost

        if has_target and target_spks is not None:
          curr_tgt_spk = str(target_spks[end_idx])
          tgt_spk_cost = (
              self._unit_len(self.speaker_prefix)
              + self._unit_len(curr_tgt_spk)
              + self._unit_len(self.speaker_suffix)
              + (1 if end_idx > start_idx else 0)
              if curr_tgt_spk != prev_tgt_spk
              else 0
          )
          new_tgt_len = running_tgt_len + w_len + tgt_spk_cost
        else:
          new_tgt_len = 0

        if end_idx > start_idx and (
            new_in_len > self.max_input_length
            or (has_target and new_tgt_len > self.max_target_length)
        ):
          break

        running_in_len = new_in_len
        running_tgt_len = new_tgt_len
        prev_in_spk = curr_in_spk
        if has_target and target_spks is not None:
          prev_tgt_spk = str(target_spks[end_idx])
        end_idx += 1

      if end_idx == start_idx:
        end_idx = start_idx + 1

      chunk_words = list(words[start_idx:end_idx])
      chunk_in_spks = [str(s) for s in input_spks[start_idx:end_idx]]
      diarized_in = create_diarized_text(
          chunk_words,
          chunk_in_spks,
          self.speaker_prefix,
          self.speaker_suffix,
      )
      curr_prompt = self.prompt_prefix + diarized_in + self.prompt_suffix

      if has_target and target_spks is not None:
        chunk_tgt_spks = [str(s) for s in target_spks[start_idx:end_idx]]
        diarized_tgt = create_diarized_text(
            chunk_words,
            chunk_tgt_spks,
            self.speaker_prefix,
            self.speaker_suffix,
        )
        curr_target = diarized_tgt + self.completion_suffix
        tgt_spk_str = " ".join(chunk_tgt_spks)
      else:
        curr_target = ""
        tgt_spk_str = ""

      yield {
          "chunk_id": f"{utt_id}_seg{seg_idx}",
          "utterance_id": utt_id,
          "start_idx": start_idx,
          "end_idx": end_idx,
          "prompt": curr_prompt,
          "target": curr_target,
          "words": " ".join(chunk_words),
          "input_spk": " ".join(chunk_in_spks),
          "target_spk": tgt_spk_str,
      }
      if end_idx >= total_words:
        break
      if self.overlap_words > 0:
        start_idx = max(start_idx + 1, end_idx - self.overlap_words)
      else:
        start_idx = end_idx
      seg_idx += 1


def truncate_completion_suffix(
    completion: str,
    completion_suffix: str = configs.COMPLETION_SUFFIX,
) -> str:
  """Truncates completion at the first suffix/turn tag and strips ctrl tags."""
  text = _THOUGHT_BLOCK_RE.sub("", completion)
  text = _XML_THOUGHT_RE.sub("", text).strip()
  markers: List[str] = []
  suf = completion_suffix.strip()
  if suf:
    markers.append(suf)
  for m in ("<turn|>", "<|endoftext|>", "<eos>", "<end_of_turn>"):
    if m not in markers:
      markers.append(m)
  cut_idx = len(text)
  for marker in markers:
    pos = text.find(marker)
    if pos != -1 and pos < cut_idx:
      cut_idx = pos
  return strip_control_tokens(text[:cut_idx]).strip()


def reconcile_chunk_speakers_hungarian(
    utt_words: Sequence[str],
    utt_hyp_spks: Sequence[str],
    chunk_completions: Sequence[str],
    chunker: Optional[UtteranceChunker] = None,
    use_locality_gate: bool = True,
    max_local_span_words: int = 5,
    max_ghost_cluster_words: int = 15,
    max_two_spk_span_words: int = 15,
    max_chunk_word_edit_rate: float = 0.0,
) -> Tuple[str, str]:
  """Reconciles chunk-level LLM completions via TPST and Hungarian matching."""
  if not utt_words or not utt_hyp_spks:
    return "", ""
  if chunker is None:
    chunker = UtteranceChunker()

  chunks = list(chunker.chunk_utterance_fields(utt_words, utt_hyp_spks))
  reconciled_raw: List[str] = []

  for idx, chunk in enumerate(chunks):
    s_i = chunk["start_idx"]
    e_i = chunk["end_idx"]
    c_words = list(utt_words[s_i:e_i])
    c_hyp_spks = [int(x) for x in utt_hyp_spks[s_i:e_i]]
    c_ref_spks = [
        int(reconciled_raw[k])
        if k < len(reconciled_raw)
        else int(utt_hyp_spks[k])
        for k in range(s_i, e_i)
    ]
    already = max(0, len(reconciled_raw) - s_i)

    raw_comp = (
        chunk_completions[idx] if idx < len(chunk_completions) else None
    )
    if raw_comp is not None and str(raw_comp).strip():
      comp = truncate_completion_suffix(
          str(raw_comp), chunker.completion_suffix
      )
      llm_text, llm_spk = extract_text_and_spk(
          comp,
          speaker_prefix=chunker.speaker_prefix,
          speaker_suffix=chunker.speaker_suffix,
      )
      llm_norm_words = normalize_text(llm_text).split()
      hyp_norm_words = normalize_text(" ".join(c_words)).split()
      reject_chunk = False
      if max_chunk_word_edit_rate > 0.0 and hyp_norm_words:
        if not llm_norm_words:
          reject_chunk = True
        else:
          edit_d = levenshtein_distance(hyp_norm_words, llm_norm_words)
          if edit_d / float(len(hyp_norm_words)) > max_chunk_word_edit_rate:
            reject_chunk = True
      if reject_chunk:
        reconciled_raw.extend(str(x) for x in c_hyp_spks[already:])
        continue
      transferred_str = transcript_preserving_speaker_transfer(
          src_text=llm_text,
          src_spk=llm_spk,
          tgt_text=" ".join(c_words),
          tgt_spk=" ".join(str(x) for x in c_hyp_spks),
      )
      c_llm_spks = [int(x) for x in transferred_str.split()]
      if len(c_llm_spks) == len(c_hyp_spks):
        if max_chunk_word_edit_rate > 0.0 and len(c_hyp_spks) >= 40:
          orig_runs = _count_speaker_runs(c_hyp_spks)
          new_runs = _count_speaker_runs(c_llm_spks)
          if new_runs > max(40, 3 * orig_runs + 12):
            reconciled_raw.extend(str(x) for x in c_hyp_spks[already:])
            continue
        aligned_c = get_oracle_speakers(c_llm_spks, c_llm_spks, c_ref_spks)
        reconciled_raw.extend(str(x) for x in aligned_c[already:])
      else:
        reconciled_raw.extend(str(x) for x in c_hyp_spks[already:])
    else:
      reconciled_raw.extend(str(x) for x in c_hyp_spks[already:])

  raw_str = " ".join(reconciled_raw)
  if use_locality_gate:
    gated = apply_locality_gated_speaker_transfer(
        utt_hyp_spks,
        reconciled_raw,
        max_local_span_words=max_local_span_words,
        max_ghost_cluster_words=max_ghost_cluster_words,
        max_two_spk_span_words=max_two_spk_span_words,
    )
    return raw_str, " ".join(gated)
  return raw_str, raw_str


ChunkedPromptBuilder = UtteranceChunker
