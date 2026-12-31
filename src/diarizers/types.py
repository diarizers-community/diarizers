"""Core data structures for Diarizers transcripts, segments, and metrics."""

import dataclasses
import json
import re
from typing import Any, Dict, List, Optional, Sequence
import unicodedata

from diarizers import configs


def _format_timestamp_srt(seconds: float) -> str:
  """Formats seconds as HH:MM:SS,mmm for SRT subtitles."""
  total_ms = max(0, int(round(seconds * 1000)))
  ms = total_ms % 1000
  total_s = total_ms // 1000
  s = total_s % 60
  total_m = total_s // 60
  m = total_m % 60
  h = total_m // 60
  return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_timestamp_vtt(seconds: float) -> str:
  """Formats seconds as HH:MM:SS.mmm for WebVTT subtitles."""
  return _format_timestamp_srt(seconds).replace(",", ".")


def _sanitize_rttm_token(value: Optional[str], fallback: str) -> str:
  """Sanitizes a NIST RTTM field to be non-empty with no whitespace."""
  raw = "" if value is None else str(value).strip()
  cleaned = re.sub(r"\s+", "_", raw)
  return cleaned if cleaned else fallback


def _is_cjk_or_sea_char(ch: str) -> bool:
  """Returns True for CJK, Kana, Hangul, or SEA non-space script chars."""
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


_CJK_SHARED_PUNCT = frozenset(
    "\u00b7\u2014\u2013\u2026\u2018\u2019\u201c\u201d\u2022"
)
_OPENING_NON_QUOTE_CHARS = frozenset("([{\u00bf\u00a1")
_LEADING_APOS_RE = re.compile(
    r"^'(?:\d{2}s?|tis|twas|em|cause|til|bout|round)(?![a-zA-Z0-9])",
    re.IGNORECASE,
)


def _is_opening_punct_char(ch: str) -> bool:
  """Returns True for opening brackets, inverted punct, or Pi/Ps marks."""
  return bool(ch) and (
      unicodedata.category(ch) in ("Ps", "Pi")
      or ch in _OPENING_NON_QUOTE_CHARS
  )


def _is_cjk_punct(ch: str) -> bool:
  """Returns True for fullwidth / CJK punctuation marks."""
  if not ch:
    return False
  cp = ord(ch)
  return (
      (0x3000 <= cp <= 0x303F)
      or (0xFF00 <= cp <= 0xFFEF)
      or cp in (0x30FB, 0x30A0)
  )


def _tok_last_script_is_cjk(tok: str, fallback: bool) -> bool:
  """Returns whether the last non-punct script char in ``tok`` is CJK."""
  for ch in reversed(tok):
    cat = unicodedata.category(ch)
    if cat.startswith("M") or ch.isspace():
      continue
    if _is_cjk_or_sea_char(ch):
      return True
    if cat.startswith("P") or _is_cjk_punct(ch) or ch in _CJK_SHARED_PUNCT:
      continue
    return False
  return fallback


def _ends_with_cjk_context(tok: str, prev_script_cjk: bool) -> bool:
  """Returns True when ``tok`` ends in a CJK/SEA or CJK-punct context."""
  if not tok:
    return False
  i = len(tok) - 1
  while i >= 0 and unicodedata.category(tok[i]).startswith("M"):
    i -= 1
  if i < 0:
    return prev_script_cjk
  last_ch = tok[i]
  if _is_cjk_or_sea_char(last_ch) or _is_cjk_punct(last_ch):
    return True
  if last_ch not in _CJK_SHARED_PUNCT:
    return False
  while i >= 0 and (
      tok[i] in _CJK_SHARED_PUNCT
      or _is_cjk_punct(tok[i])
      or unicodedata.category(tok[i]).startswith("M")
  ):
    i -= 1
  if i < 0:
    return prev_script_cjk
  return _is_cjk_or_sea_char(tok[i]) or _is_cjk_punct(tok[i])


def _starts_with_cjk_context(tok: str, next_tok: Optional[str]) -> bool:
  """Returns True when ``tok`` starts in a CJK/SEA or CJK-punct context."""
  if not tok:
    return False
  first_ch = tok[0]
  if _is_cjk_or_sea_char(first_ch) or _is_cjk_punct(first_ch):
    return True
  if first_ch not in _CJK_SHARED_PUNCT:
    return False
  i = 0
  while i < len(tok) and (
      tok[i] in _CJK_SHARED_PUNCT or _is_cjk_punct(tok[i])
  ):
    i += 1
  if i < len(tok):
    return _is_cjk_or_sea_char(tok[i]) or _is_cjk_punct(tok[i])
  if next_tok is not None:
    return _starts_with_cjk_context(next_tok, None)
  return unicodedata.category(first_ch) not in ("Ps", "Pi")


def _is_closing_ascii_quote_tok(
    tok: str,
    open_dquote: bool,
    open_squote: bool,
) -> bool:
  """Returns True for standalone closing ASCII quote (+ trailing punct)."""
  if not tok or not all(
      unicodedata.category(c).startswith("P") for c in tok
  ):
    return False
  first = tok[0]
  if first == '"':
    if open_dquote:
      return True
    return (
        len(tok) > 1
        and tok[1] not in ('"', "'")
        and not _is_opening_punct_char(tok[1])
    )
  if first == "'":
    if open_squote:
      return True
    return (
        len(tok) > 1
        and tok[1] not in ('"', "'")
        and not _is_opening_punct_char(tok[1])
    )
  return False


def _update_quote_open(tok: str, is_open: bool, quote: str = '"') -> bool:
  """Updates ASCII quote open state across a token."""
  if quote not in tok:
    return is_open
  first_alnum = next(
      (i for i, ch in enumerate(tok) if ch.isalnum()), len(tok)
  )
  last_alnum = next(
      (i for i in range(len(tok) - 1, -1, -1) if tok[i].isalnum()), -1
  )
  if last_alnum == -1:
    state = is_open
    n = len(tok)
    for idx, ch in enumerate(tok):
      if ch != quote:
        continue
      prev_is_close = idx > 0 and (
          unicodedata.category(tok[idx - 1]) in ("Pe", "Pf")
          or tok[idx - 1] in ".!?"
      )
      next_is_trail = (
          idx + 1 < n
          and tok[idx + 1] not in ('"', "'")
          and not _is_opening_punct_char(tok[idx + 1])
      )
      if state:
        state = False
      elif prev_is_close or next_is_trail:
        state = False
      else:
        state = True
    return state
  state = is_open
  for i, ch in enumerate(tok):
    if ch != quote:
      continue
    if i < first_alnum:
      if ch == "'" and _LEADING_APOS_RE.match(tok[i:]):
        continue
      state = True
    elif i > last_alnum:
      state = False
  return state


def join_display_words(words: List[str]) -> str:
  """Joins tokens with natural spacing for both Latin and CJK/SEA scripts."""
  non_empty = [tok for tok in words if tok]
  if not non_empty:
    return ""
  first = non_empty[0]
  out: List[str] = [first]
  open_dquote = _update_quote_open(first, False, '"')
  open_squote = _update_quote_open(first, False, "'")
  prev_opened_dquote = open_dquote and first.endswith('"')
  prev_opened_squote = open_squote and first.endswith("'")
  prev_script_cjk = _tok_last_script_is_cjk(first, False)
  n = len(non_empty)
  for idx in range(1, n):
    tok = non_empty[idx]
    next_tok = non_empty[idx + 1] if idx + 1 < n else None
    prev = out[-1]
    prev_ch = prev[-1]
    curr_ch = tok[0]
    prev_cat = unicodedata.category(prev_ch)
    curr_cat = unicodedata.category(curr_ch)
    prev_cjk = _ends_with_cjk_context(prev, prev_script_cjk)
    curr_cjk = _starts_with_cjk_context(tok, next_tok)
    attach_cjk_punct = _is_cjk_punct(curr_ch) and curr_cat not in ("Ps", "Pi")
    attach_ascii_punct = curr_ch in ",.!?;:" and all(
        unicodedata.category(c).startswith("P") for c in tok
    )
    is_closing_quote = _is_closing_ascii_quote_tok(
        tok, open_dquote, open_squote
    )
    if (
        (prev_cjk and curr_cjk)
        or (prev_cat in ("Ps", "Pi"))
        or (prev_ch in ("\u00bf", "\u00a1"))
        or prev_opened_dquote
        or prev_opened_squote
        or (curr_cat in ("Pe", "Pf"))
        or is_closing_quote
        or attach_cjk_punct
        or attach_ascii_punct
    ):
      out.append(tok)
    else:
      out.append(" " + tok)
    was_dopen = open_dquote
    was_sopen = open_squote
    open_dquote = _update_quote_open(tok, open_dquote, '"')
    open_squote = _update_quote_open(tok, open_squote, "'")
    prev_opened_dquote = (
        (not was_dopen) and open_dquote and tok.endswith('"')
    )
    prev_opened_squote = (
        (not was_sopen) and open_squote and tok.endswith("'")
    )
    prev_script_cjk = _tok_last_script_is_cjk(tok, prev_script_cjk)
  return "".join(out)


def _speakers_use_zero_based(
    speakers: Sequence[str],
    speaker_prefix: str = "SPEAKER_",
) -> bool:
  """Detects whether numeric speaker IDs in a sequence start at 0."""
  pref_low = speaker_prefix.lower() if speaker_prefix else ""
  for raw in speakers:
    s = str(raw).strip()
    if pref_low and s.lower().startswith(pref_low):
      s = s[len(speaker_prefix):]
    try:
      if int(s) == 0:
        return True
    except ValueError:
      continue
  return False


def format_pyannote_speaker_label(
    speaker: str,
    speaker_prefix: str = "SPEAKER_",
    zero_based: bool = False,
) -> str:
  """Formats a speaker ID cleanly for ``pyannote.core.Annotation``."""
  spk = str(speaker).strip()
  if not speaker_prefix:
    return spk
  if spk.startswith(speaker_prefix):
    return spk
  if spk.lower().startswith(speaker_prefix.lower()):
    suffix = spk[len(speaker_prefix):]
    try:
      num = int(suffix)
      idx = num if zero_based else max(0, num - 1)
      return f"{speaker_prefix}{idx:02d}"
    except ValueError:
      return f"{speaker_prefix}{suffix}"
  try:
    num = int(spk)
    idx = num if zero_based else max(0, num - 1)
    return f"{speaker_prefix}{idx:02d}"
  except ValueError:
    return f"{speaker_prefix}{spk}"


@dataclasses.dataclass
class WordSegment:
  """A transcribed word with start and end timestamps in seconds."""

  word: str
  start: float
  end: float
  speaker: Optional[str] = None
  display_word: Optional[str] = None
  confidence: Optional[float] = None

  @property
  def display_text(self) -> str:
    """Returns cased/punctuated display token when available, else word."""
    return self.display_word if self.display_word else self.word

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {
        "word": self.word,
        "start": round(float(self.start), 3),
        "end": round(float(self.end), 3),
    }
    if self.speaker is not None:
      out["speaker"] = str(self.speaker)
    if self.display_word is not None and self.display_word != self.word:
      out["display_word"] = self.display_word
    if self.confidence is not None:
      out["confidence"] = round(float(self.confidence), 4)
    return out


@dataclasses.dataclass
class SpeakerChangeEvent:
  """A detected speaker-change (``<st>``) boundary between words or turns."""

  time_sec: float
  word_index: int
  confidence: float = 1.0
  source: str = "whisper_scd"

  def to_dict(self) -> dict[str, Any]:
    return {
        "time_sec": round(float(self.time_sec), 3),
        "word_index": int(self.word_index),
        "confidence": round(float(self.confidence), 4),
        "source": str(self.source),
    }


@dataclasses.dataclass
class SpeakerTurn:
  """A contiguous speaker turn with start and end timestamps in seconds."""

  start: float
  end: float
  speaker: str
  text: str = ""

  @property
  def duration(self) -> float:
    return max(0.0, float(self.end) - float(self.start))

  def to_dict(self) -> dict[str, Any]:
    return {
        "start": round(float(self.start), 3),
        "end": round(float(self.end), 3),
        "speaker": str(self.speaker),
        "text": self.text,
    }


@dataclasses.dataclass
class DiarizedWord:
  """A word aligned with both initial acoustic and LLM-refined speakers."""

  word: str
  start: float
  end: float
  acoustic_speaker: str = "1"
  speaker: str = "1"
  display_word: Optional[str] = None
  acoustic_confidence: Optional[float] = None
  second_best_speaker: Optional[str] = None
  second_best_confidence: Optional[float] = None

  @property
  def display_text(self) -> str:
    """Returns cased/punctuated display token when available, else word."""
    return self.display_word if self.display_word else self.word

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {
        "word": self.word,
        "start": round(float(self.start), 3),
        "end": round(float(self.end), 3),
        "acoustic_speaker": str(self.acoustic_speaker),
        "speaker": str(self.speaker),
    }
    if self.display_word is not None and self.display_word != self.word:
      out["display_word"] = self.display_word
    if self.acoustic_confidence is not None:
      out["acoustic_confidence"] = round(float(self.acoustic_confidence), 4)
    if self.second_best_speaker is not None:
      out["second_best_speaker"] = str(self.second_best_speaker)
    if self.second_best_confidence is not None:
      out["second_best_confidence"] = round(
          float(self.second_best_confidence), 4
      )
    return out


@dataclasses.dataclass
class DiarizedTranscript:
  """Complete output of the 4-stage Diarizers pipeline."""

  utterance_id: str = "utt"
  words: List[DiarizedWord] = dataclasses.field(default_factory=list)
  hyp_text: str = ""
  hyp_spk: str = ""
  hyp_spk_llm_raw: str = ""
  hyp_spk_llm: str = ""
  diarized_before_llm: str = ""
  diarized_after_llm: str = ""
  duration_sec: Optional[float] = None
  frame_probs: Optional[Any] = dataclasses.field(default=None, repr=False)
  frame_dt: float = 10.0 / 295.0
  speaker_to_col: Dict[str, int] = dataclasses.field(
      default_factory=dict, repr=False
  )
  word_timestamps_source: str = "asr"
  language: Optional[str] = None
  scd_events: List[SpeakerChangeEvent] = dataclasses.field(
      default_factory=list
  )

  def word_list(self, preserve_punctuation: bool = False) -> List[str]:
    """Returns list of transcribed words (normalized by default)."""
    if self.words:
      if preserve_punctuation:
        return [w.display_text for w in self.words]
      return [w.word for w in self.words]
    return self.hyp_text.split()

  def speaker_list(self, use_llm_speaker: bool = True) -> List[str]:
    """Returns list of per-word speaker labels."""
    if self.words:
      return [
          w.speaker if use_llm_speaker else w.acoustic_speaker
          for w in self.words
      ]
    return (self.hyp_spk_llm if use_llm_speaker else self.hyp_spk).split()

  def get_turns(
      self,
      use_llm_speaker: bool = True,
      max_gap_sec: Optional[float] = None,
      pad_sec: float = 0.0,
      preserve_punctuation: bool = True,
  ) -> List[SpeakerTurn]:
    """Groups contiguous words from the same speaker into SpeakerTurns."""
    if not self.words:
      return []
    turns: List[SpeakerTurn] = []
    first = self.words[0]
    curr_spk = first.speaker if use_llm_speaker else first.acoustic_speaker
    curr_start = float(first.start)
    curr_end = float(first.end)
    curr_words = [
        first.display_text if preserve_punctuation else first.word
    ]

    def _emit(s: float, e: float, spk: str, ws: List[str]) -> None:
      s_p = max(0.0, s - pad_sec)
      e_p = e + pad_sec
      if self.duration_sec is not None and self.duration_sec > 0.0:
        e_p = min(float(self.duration_sec), e_p)
      turn_txt = (
          join_display_words(ws) if preserve_punctuation else " ".join(ws)
      )
      turns.append(
          SpeakerTurn(
              start=s_p,
              end=max(s_p, e_p),
              speaker=spk,
              text=turn_txt,
          )
      )

    for w in self.words[1:]:
      spk = w.speaker if use_llm_speaker else w.acoustic_speaker
      gap = float(w.start) - curr_end
      split_gap = max_gap_sec is not None and gap > float(max_gap_sec)
      tok = w.display_text if preserve_punctuation else w.word
      if spk == curr_spk and not split_gap:
        curr_end = max(curr_end, float(w.end))
        curr_words.append(tok)
      else:
        _emit(curr_start, curr_end, curr_spk, curr_words)
        curr_spk = spk
        curr_start = float(w.start)
        curr_end = float(w.end)
        curr_words = [tok]

    _emit(curr_start, curr_end, curr_spk, curr_words)
    return turns

  def get_rttm_turns(
      self,
      use_llm_speaker: bool = True,
      mode: str = "auto",
      allow_overlap: bool = True,
      primary_threshold: float = 0.40,
      overlap_threshold: float = 0.55,
      min_duration_on: float = 0.10,
      min_duration_off: float = 0.10,
      max_margin: float = 0.50,
      max_gap_sec: Optional[float] = None,
      pad_sec: float = 0.0,
  ) -> List[SpeakerTurn]:
    """Builds DER/JER-calibrated RTTM SpeakerTurns.

    Modes:
      - ``"auto"``: uses ``"hybrid"`` when Stage 2 ``frame_probs`` are present
        and ``use_llm_speaker=True``, ``"acoustic"`` when ``frame_probs`` are
        present and ``use_llm_speaker=False``, or ``"words"`` otherwise.
      - ``"hybrid"``: acoustic-margin-gated Stage 2 + Stage 4 fusion decoded
        with two-threshold overlap-aware decoding (lowest Strict & NIST DER).
      - ``"acoustic"``: pure Stage 2 two-threshold overlap-aware decoding.
      - ``"words"``: word-span grouping with optional ``max_gap_sec``/``pad``.
    """
    resolved = (mode or "auto").strip().lower()
    has_probs = (
        self.frame_probs is not None
        and getattr(self.frame_probs, "ndim", 0) == 2
        and self.frame_probs.shape[0] > 0
        and self.frame_probs.shape[1] >= 1
    )
    if resolved == "auto":
      if has_probs:
        resolved = "hybrid" if use_llm_speaker else "acoustic"
      else:
        resolved = "words"
    elif resolved in ("hybrid", "acoustic") and not has_probs:
      resolved = "words"

    if resolved == "words":
      return self.get_turns(
          use_llm_speaker=use_llm_speaker,
          max_gap_sec=max_gap_sec,
          pad_sec=pad_sec,
      )

    from diarizers import alignment  # pylint: disable=g-import-not-at-top
    from diarizers import diarization  # pylint: disable=g-import-not-at-top

    probs = self.frame_probs
    if (
        resolved == "hybrid"
        and use_llm_speaker
        and self.words
        and self.speaker_to_col
    ):
      ac_spks = [w.acoustic_speaker for w in self.words]
      llm_spks = [w.speaker for w in self.words]
      probs = alignment.fuse_frame_probs_with_llm(
          probs,
          frame_dt=float(self.frame_dt),
          words=self.words,
          acoustic_spks=ac_spks,
          llm_spks=llm_spks,
          speaker_to_col=self.speaker_to_col,
          merge_swap_gap=0.35,
          pad_sec=0.0,
          blend_alpha=1.0,
          active_thresh=0.25,
          max_margin=float(max_margin),
      )

    col_to_spk = (
        alignment.build_col_to_speaker_map(probs.shape[1], self.speaker_to_col)
        if self.speaker_to_col
        else None
    )

    dur_sec = (
        float(self.duration_sec)
        if self.duration_sec is not None and self.duration_sec > 0.0
        else (
            max((float(w.end) for w in self.words), default=0.0)
            if self.words
            else float(probs.shape[0]) * float(self.frame_dt)
        )
    )
    turns = diarization.probs_to_rttm_turns(
        probs,
        frame_dt=float(self.frame_dt),
        duration_sec=dur_sec,
        primary_threshold=float(primary_threshold),
        overlap_threshold=float(overlap_threshold),
        min_duration_on=float(min_duration_on),
        min_duration_off=float(min_duration_off),
        allow_overlap=bool(allow_overlap),
        speaker_labels=col_to_spk or None,
    )
    if not turns and self.words:
      return self.get_turns(
          use_llm_speaker=use_llm_speaker,
          max_gap_sec=max_gap_sec,
          pad_sec=pad_sec,
      )
    return turns

  def to_text(
      self,
      use_llm_speaker: bool = True,
      speaker_prefix: str = configs.SPEAKER_PREFIX,
      speaker_suffix: str = configs.SPEAKER_SUFFIX,
      use_new_line: bool = False,
      preserve_punctuation: bool = True,
  ) -> str:
    """Formats transcript with speaker tags."""
    if not self.words:
      return (
          self.diarized_after_llm
          if use_llm_speaker
          else self.diarized_before_llm
      )
    parts: List[str] = []
    prev_spk = ""
    turn_tokens: List[str] = []

    def _flush_turn() -> None:
      if not turn_tokens:
        return
      if preserve_punctuation:
        parts.append(join_display_words(turn_tokens))
      else:
        parts.append(" ".join(turn_tokens))
      turn_tokens.clear()

    for w in self.words:
      spk = w.speaker if use_llm_speaker else w.acoustic_speaker
      if spk != prev_spk:
        _flush_turn()
        if prev_spk and use_new_line:
          parts.append("\n")
        parts.append(f"{speaker_prefix}{spk}{speaker_suffix}")
        prev_spk = spk
      turn_tokens.append(w.display_text if preserve_punctuation else w.word)
    _flush_turn()
    return " ".join(parts)

  def to_diarized_text(
      self,
      use_llm_speaker: bool = True,
      speaker_prefix: str = configs.SPEAKER_PREFIX,
      speaker_suffix: str = configs.SPEAKER_SUFFIX,
      use_new_line: bool = False,
      preserve_punctuation: bool = True,
  ) -> str:
    """Alias for to_text() formatting transcript with speaker tags."""
    return self.to_text(
        use_llm_speaker=use_llm_speaker,
        speaker_prefix=speaker_prefix,
        speaker_suffix=speaker_suffix,
        use_new_line=use_new_line,
        preserve_punctuation=preserve_punctuation,
    )

  def to_rttm(
      self,
      use_llm_speaker: bool = True,
      recording_id: Optional[str] = None,
      mode: str = "auto",
      allow_overlap: bool = True,
      primary_threshold: float = 0.40,
      overlap_threshold: float = 0.55,
      min_duration_on: float = 0.10,
      min_duration_off: float = 0.10,
      max_margin: float = 0.50,
      max_gap_sec: Optional[float] = None,
      pad_sec: float = 0.0,
  ) -> str:
    """Formats speaker turns as NIST RTTM lines."""
    rec_id = _sanitize_rttm_token(recording_id or self.utterance_id, "audio")
    lines: List[str] = []
    turns = self.get_rttm_turns(
        use_llm_speaker=use_llm_speaker,
        mode=mode,
        allow_overlap=allow_overlap,
        primary_threshold=primary_threshold,
        overlap_threshold=overlap_threshold,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
        max_margin=max_margin,
        max_gap_sec=max_gap_sec,
        pad_sec=pad_sec,
    )
    for turn in turns:
      dur = max(0.01, turn.duration)
      raw_spk = _sanitize_rttm_token(turn.speaker, "1")
      rttm_spk = (
          raw_spk
          if raw_spk.lower().startswith("speaker_")
          else f"speaker_{raw_spk}"
      )
      line = (
          f"SPEAKER {rec_id} 1 {turn.start:.3f} {dur:.3f} "
          f"<NA> <NA> {rttm_spk} <NA> <NA>"
      )
      lines.append(line)
    return "\n".join(lines)

  def to_pyannote_annotation(
      self,
      use_llm_speaker: bool = True,
      recording_id: Optional[str] = None,
      mode: str = "auto",
      allow_overlap: bool = True,
      speaker_prefix: str = "SPEAKER_",
  ) -> Any:
    """Exports speaker turns as a ``pyannote.core.Annotation`` object."""
    try:
      from pyannote.core import Annotation
      from pyannote.core import Segment
    except ImportError as exc:
      raise ImportError(
          "to_pyannote_annotation() requires pyannote.core "
          "(pip install pyannote.core)."
      ) from exc

    rec_id = recording_id or self.utterance_id
    ann = Annotation(uri=rec_id)
    turns = self.get_rttm_turns(
        use_llm_speaker=use_llm_speaker,
        mode=mode,
        allow_overlap=allow_overlap,
    )
    zero_based = _speakers_use_zero_based(
        [t.speaker for t in turns], speaker_prefix=speaker_prefix
    )
    for idx, turn in enumerate(turns):
      if turn.end <= turn.start:
        continue
      spk_label = format_pyannote_speaker_label(
          turn.speaker,
          speaker_prefix=speaker_prefix,
          zero_based=zero_based,
      )
      ann[Segment(turn.start, turn.end), f"t{idx}"] = spk_label
    return ann

  def to_srt(
      self,
      use_llm_speaker: bool = True,
      preserve_punctuation: bool = True,
  ) -> str:
    """Formats speaker turns as SubRip (.srt) subtitles."""
    blocks: List[str] = []
    for idx, turn in enumerate(
        self.get_turns(
            use_llm_speaker=use_llm_speaker,
            preserve_punctuation=preserve_punctuation,
        ),
        start=1,
    ):
      t_s = _format_timestamp_srt(turn.start)
      t_e = _format_timestamp_srt(max(turn.start + 0.05, turn.end))
      raw_spk = str(turn.speaker).strip() or "1"
      label = (
          raw_spk
          if raw_spk.lower().startswith(("speaker_", "speaker "))
          else f"Speaker {raw_spk}"
      )
      blocks.append(f"{idx}\n{t_s} --> {t_e}\n[{label}] {turn.text}")
    return "\n\n".join(blocks)

  def to_vtt(
      self,
      use_llm_speaker: bool = True,
      preserve_punctuation: bool = True,
  ) -> str:
    """Formats speaker turns as WebVTT (.vtt) subtitles."""
    lines = ["WEBVTT", ""]
    for turn in self.get_turns(
        use_llm_speaker=use_llm_speaker,
        preserve_punctuation=preserve_punctuation,
    ):
      t_s = _format_timestamp_vtt(turn.start)
      t_e = _format_timestamp_vtt(max(turn.start + 0.05, turn.end))
      raw_spk = str(turn.speaker).strip() or "1"
      label = (
          raw_spk
          if raw_spk.lower().startswith(("speaker_", "speaker "))
          else f"Speaker {raw_spk}"
      )
      lines.append(f"{t_s} --> {t_e}")
      lines.append(f"<v {label}>{turn.text}")
      lines.append("")
    return "\n".join(lines).strip()

  def to_dict(self) -> dict[str, Any]:
    """Serializes transcript to a JSON-compatible dictionary."""
    out: dict[str, Any] = {
        "utterance_id": self.utterance_id,
        "hyp_text": self.hyp_text,
        "hyp_spk": self.hyp_spk,
        "hyp_spk_llm_raw": self.hyp_spk_llm_raw,
        "hyp_spk_llm": self.hyp_spk_llm,
        "diarized_before_llm": self.diarized_before_llm,
        "diarized_after_llm": self.diarized_after_llm,
        "diarized_text": self.to_text(
            use_llm_speaker=True, preserve_punctuation=True
        ),
        "words": [w.to_dict() for w in self.words],
        "turns": [
            t.to_dict()
            for t in self.get_turns(
                use_llm_speaker=True, preserve_punctuation=True
            )
        ],
    }
    if self.language is not None:
      out["language"] = self.language
    if self.scd_events:
      out["scd_events"] = [ev.to_dict() for ev in self.scd_events]
    return out

  def to_json(self, indent: int = 2) -> str:
    """Serializes transcript to a formatted JSON string."""
    return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
