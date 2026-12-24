"""Drop-in ecosystem adapters for WhisperX, pyannote.audio, and RTTM files.

Allows existing ``whisperx``, ``pyannote.audio``, or external RTTM users to
apply ``DiarizationLM`` + ``LG-TPST`` post-processing in one line of code
without replacing their existing ASR or diarization stack.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import copy
import os
from typing import Any, Dict, List, Optional, Tuple, Union

from diarizers import alignment
from diarizers import asr as asr_lib
from diarizers import configs
from diarizers import evaluation
from diarizers import llm as llm_lib
from diarizers import types


def _resolve_refiner(
    refiner: Optional[llm_lib.DiarizationLMRefiner] = None,
    model_path_or_repo: Optional[str] = configs.DEFAULT_LLM_MODEL_12B,
    gguf_filename: Optional[str] = None,
    backend: str = "auto",
    device: str = "cpu",
    use_locality_gate: Optional[bool] = None,
    quantization: Optional[str] = None,
    n_gpu_layers: Optional[int] = None,
) -> llm_lib.DiarizationLMRefiner:
  """Returns ``refiner`` or builds a configured DiarizationLMRefiner."""
  if refiner is not None:
    return refiner
  eff_lg = True if use_locality_gate is None else bool(use_locality_gate)
  p_cfg = configs.PromptConfig(use_locality_gate=eff_lg)
  return llm_lib.DiarizationLMRefiner(
      model_path_or_repo=model_path_or_repo,
      gguf_filename=gguf_filename,
      backend=backend,
      prompt_config=p_cfg,
      device=device,
      quantization=quantization,
      n_gpu_layers=n_gpu_layers,
  )


def _extract_turns_any(
    annotation: Any,
    recording_id: Optional[str] = None,
) -> Tuple[List[types.SpeakerTurn], str]:
  """Extracts SpeakerTurns from pyannote Annotation, RTTM, or turn list."""
  rec_id = recording_id or "recording"
  # 1. pyannote.core.Annotation (duck-typed via itertracks)
  if hasattr(annotation, "itertracks") and callable(annotation.itertracks):
    uri = getattr(annotation, "uri", None)
    if uri and recording_id is None:
      rec_id = str(uri)
    turns: List[types.SpeakerTurn] = []
    for seg, _, label in annotation.itertracks(yield_label=True):
      turns.append(
          types.SpeakerTurn(
              start=float(seg.start),
              end=float(seg.end),
              speaker=_nonempty_speaker(label) or "1",
          )
      )
    turns.sort(key=lambda t: (t.start, t.end, t.speaker))
    return turns, rec_id

  # 2. RTTM file path or raw RTTM text
  if isinstance(annotation, (str, os.PathLike)):
    parsed = evaluation.parse_rttm(os.fspath(annotation))
    if not parsed:
      return [], rec_id
    if recording_id and recording_id in parsed:
      chosen_id = recording_id
    else:
      chosen_id = next(iter(parsed.keys()))
    turns = [
        types.SpeakerTurn(start=float(s), end=float(e), speaker=str(spk))
        for s, e, spk in parsed[chosen_id]
    ]
    turns.sort(key=lambda t: (t.start, t.end, t.speaker))
    return turns, chosen_id

  # 3. Sequence of SpeakerTurn, (start, end, spk) tuples, or dicts
  turns = []
  for item in annotation:
    if isinstance(item, types.SpeakerTurn):
      turns.append(item)
    elif isinstance(item, (tuple, list)) and len(item) >= 3:
      turns.append(
          types.SpeakerTurn(
              start=float(item[0]),
              end=float(item[1]),
              speaker=_nonempty_speaker(item[2]) or "1",
          )
      )
    elif isinstance(item, dict):
      s, e, spk = alignment._extract_turn_bounds(item)
      turns.append(types.SpeakerTurn(start=s, end=e, speaker=spk))
  turns.sort(key=lambda t: (t.start, t.end, t.speaker))
  return turns, rec_id


def _extract_words_any(words_or_transcript: Any) -> List[types.WordSegment]:
  """Extracts WordSegments from WhisperX dicts, word dicts, or turns."""
  if words_or_transcript is None:
    return []
  # WhisperX dict: {"segments": [...]} or {"word_segments": [...]}
  if isinstance(words_or_transcript, dict):
    if words_or_transcript.get("segments"):
      out: List[types.WordSegment] = []
      for seg in words_or_transcript["segments"]:
        seg_words = seg.get("words")
        seg_spk = seg.get("speaker")
        seg_start = asr_lib._opt_float(seg.get("start"))
        seg_end = asr_lib._opt_float(seg.get("end"))
        eff_start = (
            seg_start
            if seg_start is not None
            else (out[-1].end if out else None)
        )
        if seg_words:
          out.extend(
              asr_lib.word_dicts_to_word_segments(
                  seg_words,
                  default_start=eff_start,
                  default_end=seg_end,
                  default_speaker=seg_spk,
              )
          )
        else:
          out.extend(
              asr_lib.turns_to_word_segments(
                  [seg],
                  default_start=eff_start if eff_start is not None else 0.0,
              )
          )
      if out:
        return out
    if words_or_transcript.get("word_segments"):
      return _extract_words_any(words_or_transcript["word_segments"])
    if words_or_transcript.get("words"):
      return _extract_words_any(words_or_transcript["words"])
    return []

  if isinstance(words_or_transcript, types.DiarizedTranscript):
    return [
        types.WordSegment(
            word=w.word,
            start=w.start,
            end=w.end,
            speaker=w.speaker,
            display_word=w.display_word,
            confidence=w.acoustic_confidence,
        )
        for w in words_or_transcript.words
    ]

  items = list(words_or_transcript)
  if not items:
    return []
  first = items[0]
  if isinstance(first, types.WordSegment):
    return items
  if isinstance(first, types.DiarizedWord):
    return [
        types.WordSegment(
            word=w.word,
            start=w.start,
            end=w.end,
            speaker=w.speaker,
            display_word=w.display_word,
            confidence=w.acoustic_confidence,
        )
        for w in items
    ]
  return asr_lib.PrecomputedASR(items)()


def turns_to_pyannote_annotation(
    turns: Sequence[types.SpeakerTurn],
    uri: str = "recording",
    speaker_prefix: str = "SPEAKER_",
) -> Any:
  """Converts SpeakerTurns into a ``pyannote.core.Annotation`` object."""
  try:
    from pyannote.core import Annotation
    from pyannote.core import Segment
  except ImportError as exc:
    raise ImportError(
        "turns_to_pyannote_annotation() requires pyannote.core "
        "(pip install pyannote.core)."
    ) from exc

  ann = Annotation(uri=uri)
  zero_based = types._speakers_use_zero_based(
      [t.speaker for t in turns], speaker_prefix=speaker_prefix
  )
  for idx, turn in enumerate(turns):
    if turn.end <= turn.start:
      continue
    spk_lbl = types.format_pyannote_speaker_label(
        turn.speaker,
        speaker_prefix=speaker_prefix,
        zero_based=zero_based,
    )
    ann[Segment(turn.start, turn.end), f"t{idx}"] = spk_lbl
  return ann


def _nonempty_speaker(val: Any) -> Optional[str]:
  """Converts a non-empty speaker ID (including integer 0) to str."""
  if val is None:
    return None
  s = str(val).strip()
  return s if s else None


def whisperx_to_diarized_transcript(
    whisperx_result: Dict[str, Any],
    utterance_id: str = "whisperx",
) -> types.DiarizedTranscript:
  """Converts a WhisperX result dictionary into a DiarizedTranscript."""
  d_words: List[types.DiarizedWord] = []
  segments = whisperx_result.get("segments")
  last_spk = "SPEAKER_00"
  if isinstance(segments, list) and segments:
    for seg in segments:
      seg_spk = _nonempty_speaker(seg.get("speaker"))
      if seg_spk is not None:
        last_spk = seg_spk
      seg_start = asr_lib._opt_float(seg.get("start"))
      seg_end = asr_lib._opt_float(seg.get("end"))
      eff_start = (
          seg_start
          if seg_start is not None
          else (d_words[-1].end if d_words else None)
      )
      seg_words = seg.get("words")
      if isinstance(seg_words, list) and seg_words:
        w_segs = asr_lib.word_dicts_to_word_segments(
            seg_words,
            default_start=eff_start,
            default_end=seg_end,
            default_speaker=seg_spk,
        )
        # Preserve acoustic_speaker where present on matching word dicts.
        ac_list: List[Optional[str]] = []
        for wd in seg_words:
          raw_w = asr_lib._opt_str(wd.get("word")).strip()
          if not raw_w:
            continue
          n_toks = len(alignment.tokenize_with_display(raw_w))
          ac_s = _nonempty_speaker(wd.get("acoustic_speaker"))
          for _ in range(n_toks):
            ac_list.append(ac_s)
        for idx_w, ws in enumerate(w_segs):
          spk = _nonempty_speaker(ws.speaker) or last_spk
          last_spk = spk
          ac_spk = (
              ac_list[idx_w]
              if idx_w < len(ac_list) and ac_list[idx_w] is not None
              else spk
          )
          d_words.append(
              types.DiarizedWord(
                  word=ws.word,
                  start=ws.start,
                  end=ws.end,
                  acoustic_speaker=ac_spk,
                  speaker=spk,
                  display_word=ws.display_word,
                  acoustic_confidence=ws.confidence,
              )
          )
      else:
        for ws in asr_lib.turns_to_word_segments(
            [seg],
            default_start=eff_start if eff_start is not None else 0.0,
        ):
          spk = _nonempty_speaker(ws.speaker) or last_spk
          last_spk = spk
          d_words.append(
              types.DiarizedWord(
                  word=ws.word,
                  start=ws.start,
                  end=ws.end,
                  acoustic_speaker=spk,
                  speaker=spk,
                  display_word=ws.display_word,
              )
          )
  else:
    for ws in _extract_words_any(whisperx_result):
      spk = _nonempty_speaker(ws.speaker) or last_spk
      last_spk = spk
      d_words.append(
          types.DiarizedWord(
              word=ws.word,
              start=ws.start,
              end=ws.end,
              acoustic_speaker=spk,
              speaker=spk,
              display_word=ws.display_word,
              acoustic_confidence=ws.confidence,
          )
      )

  word_strs = [w.word for w in d_words]
  ac_spks = [w.acoustic_speaker for w in d_words]
  final_spks = [w.speaker for w in d_words]
  n_words = len(d_words)
  if n_words > 0:
    mapped_all = alignment.speakers_transform(ac_spks + final_spks)
    norm_ac_spks = mapped_all[:n_words]
    norm_final_spks = mapped_all[n_words:]
  else:
    norm_ac_spks = []
    norm_final_spks = []
  dur_sec = max((float(w.end) for w in d_words), default=None)
  lang = whisperx_result.get("language")
  return types.DiarizedTranscript(
      utterance_id=utterance_id,
      words=d_words,
      hyp_text=" ".join(word_strs),
      hyp_spk=" ".join(norm_ac_spks),
      hyp_spk_llm_raw=" ".join(norm_final_spks),
      hyp_spk_llm=" ".join(norm_final_spks),
      diarized_before_llm=alignment.create_diarized_text(
          word_strs, norm_ac_spks
      ),
      diarized_after_llm=alignment.create_diarized_text(
          word_strs, norm_final_spks
      ),
      duration_sec=dur_sec,
      word_timestamps_source="whisperx",
      language=str(lang) if lang else None,
  )


def _map_numeric_speaker_back(
    num_spk: str,
    id_to_orig: Dict[str, str],
    speaker_prefix_style: str,
) -> str:
  """Maps 1-indexed DiarizationLM speaker IDs back to WhisperX style."""
  if speaker_prefix_style == "numeric":
    return str(num_spk)
  if num_spk in id_to_orig:
    return id_to_orig[num_spk]
  try:
    return f"SPEAKER_{int(num_spk) - 1:02d}"
  except ValueError:
    return str(num_spk)


def refine_whisperx(
    whisperx_result: Dict[str, Any],
    refiner: Optional[llm_lib.DiarizationLMRefiner] = None,
    model_path_or_repo: Optional[str] = configs.DEFAULT_LLM_MODEL_12B,
    gguf_filename: Optional[str] = None,
    backend: str = "auto",
    device: str = "cpu",
    use_locality_gate: Optional[bool] = None,
    quantization: Optional[str] = None,
    n_gpu_layers: Optional[int] = None,
    speaker_prefix_style: str = "preserve",
    split_segments_on_speaker_change: bool = False,
    in_place: bool = False,
    utterance_id: str = "whisperx",
) -> Dict[str, Any]:
  """Refines speaker labels inside a WhisperX result dict with DiarizationLM.

  Preserves the exact WhisperX dictionary structure, original capitalization,
  punctuation, word timestamps, alignment scores, and extra fields while
  updating word-level and segment-level speaker attributions via
  ``DiarizationLM`` + ``LG-TPST``.

  Args:
    whisperx_result: Output dictionary from ``whisperx.assign_word_speakers``.
    refiner: Optional pre-initialized ``DiarizationLMRefiner``.
    model_path_or_repo: DiarizationLM model ID/path when ``refiner`` is None.
    gguf_filename: Optional GGUF filename override.
    backend: LLM backend (``"auto"``, ``"gguf"``, or ``"transformers"``).
    device: Target device (``"cpu"``, ``"cuda:0"``, etc.).
    use_locality_gate: Whether to use ``LG-TPST`` (True) or ``Raw-TPST``.
    quantization: Optional HF quantization (``"4bit"``, ``"8bit"``, or None).
    n_gpu_layers: Optional ``llama.cpp`` GPU offload layer count.
    speaker_prefix_style: ``"preserve"`` keeps original WhisperX labels (e.g.
      ``"SPEAKER_00"``); ``"numeric"`` outputs ``"1"``, ``"2"``, ...
    split_segments_on_speaker_change: If True, splits WhisperX segments
      whenever refined word speakers change mid-segment.
    in_place: If True, mutates ``whisperx_result``; otherwise returns a copy.
    utterance_id: Identifier passed to the chunker.

  Returns:
    Refined WhisperX dictionary with updated ``"speaker"`` labels and original
    ``"acoustic_speaker"`` retained on each word dict.
  """
  result = whisperx_result if in_place else copy.deepcopy(whisperx_result)
  segments = result.get("segments")
  if not segments:
    return result

  # Collect alignable word references across all segments
  # Each entry: (seg_idx, word_idx_or_None, norm_tokens, orig_speaker)
  word_refs: List[Tuple[int, Optional[int], List[str], str]] = []
  last_spk = "SPEAKER_00"
  for s_idx, seg in enumerate(segments):
    seg_spk = _nonempty_speaker(seg.get("speaker"))
    if seg_spk is not None:
      last_spk = seg_spk
    seg_words = seg.get("words")
    if isinstance(seg_words, list) and seg_words:
      for w_idx, w_dict in enumerate(seg_words):
        raw_w = asr_lib._opt_str(w_dict.get("word")).strip()
        w_spk = _nonempty_speaker(w_dict.get("speaker"))
        if w_spk is None:
          w_spk = seg_spk if seg_spk is not None else last_spk
        last_spk = w_spk
        pairs = alignment.tokenize_with_display(raw_w) if raw_w else []
        norms = [nw for nw, _ in pairs]
        word_refs.append((s_idx, w_idx, norms, w_spk))
    else:
      raw_txt = asr_lib._opt_str(seg.get("text")).strip()
      pairs = alignment.tokenize_with_display(raw_txt) if raw_txt else []
      if pairs:
        word_refs.append((s_idx, None, [nw for nw, _ in pairs], last_spk))

  flat_words: List[str] = []
  flat_orig_spks: List[str] = []
  ref_spans: List[Tuple[int, int]] = []
  for _, _, norms, orig_spk in word_refs:
    st = len(flat_words)
    for nw in norms:
      flat_words.append(nw)
      flat_orig_spks.append(orig_spk)
    ref_spans.append((st, len(flat_words)))

  if not flat_words:
    return result

  norm_spks = alignment.speakers_transform(flat_orig_spks)
  id_to_orig: Dict[str, str] = {}
  for num_id, orig_lbl in zip(norm_spks, flat_orig_spks):
    if num_id not in id_to_orig:
      id_to_orig[num_id] = orig_lbl

  active_refiner = _resolve_refiner(
      refiner=refiner,
      model_path_or_repo=model_path_or_repo,
      gguf_filename=gguf_filename,
      backend=backend,
      device=device,
      use_locality_gate=use_locality_gate,
      quantization=quantization,
      n_gpu_layers=n_gpu_layers,
  )
  use_lg = (
      active_refiner.prompt_config.use_locality_gate
      if use_locality_gate is None
      else bool(use_locality_gate)
  )
  raw_tpst, lg_tpst, _ = active_refiner.refine_utterance(
      hyp_text=" ".join(flat_words),
      hyp_spk=" ".join(norm_spks),
      utt_id=utterance_id,
      use_locality_gate=use_lg,
  )
  chosen_spks = (lg_tpst if use_lg else raw_tpst).split()
  if len(chosen_spks) != len(flat_words):
    chosen_spks = norm_spks

  relabeled = sum(1 for a, b in zip(norm_spks, chosen_spks) if a != b)

  # Write refined speakers back to word dicts (keeping punctuation-only tokens)
  seg_votes: Dict[int, Counter] = {}
  last_mapped = _map_numeric_speaker_back(
      chosen_spks[0], id_to_orig, speaker_prefix_style
  )
  for (s_idx, w_idx, _, orig_spk), (st, en) in zip(word_refs, ref_spans):
    if en > st:
      maj_num = Counter(chosen_spks[st:en]).most_common(1)[0][0]
      mapped = _map_numeric_speaker_back(
          maj_num, id_to_orig, speaker_prefix_style
      )
      last_mapped = mapped
    else:
      mapped = last_mapped
    seg_votes.setdefault(s_idx, Counter())[mapped] += max(1, en - st)
    if w_idx is not None:
      w_dict = segments[s_idx]["words"][w_idx]
      w_dict.setdefault("acoustic_speaker", orig_spk)
      w_dict["speaker"] = mapped

  # Update segment-level speakers (and optionally split multi-speaker segments)
  new_segments: List[Dict[str, Any]] = []
  for s_idx, seg in enumerate(segments):
    seg_words = seg.get("words")
    if (
        split_segments_on_speaker_change
        and isinstance(seg_words, list)
        and len(seg_words) > 1
    ):
      groups: List[List[Dict[str, Any]]] = [[seg_words[0]]]
      for wd in seg_words[1:]:
        if wd.get("speaker") == groups[-1][-1].get("speaker"):
          groups[-1].append(wd)
        else:
          groups.append([wd])
      for grp in groups:
        sub_seg = dict(seg)
        sub_seg["words"] = grp
        sub_seg["speaker"] = grp[0].get("speaker", seg.get("speaker"))
        sub_seg["text"] = types.join_display_words([
            asr_lib._opt_str(w.get("word")).strip()
            for w in grp
            if w.get("word") is not None
        ])
        starts = [
            s for s in (asr_lib._opt_float(w.get("start")) for w in grp)
            if s is not None
        ]
        ends = [
            e for e in (asr_lib._opt_float(w.get("end")) for w in grp)
            if e is not None
        ]
        if starts:
          sub_seg["start"] = starts[0]
        if ends:
          sub_seg["end"] = ends[-1]
        new_segments.append(sub_seg)
    else:
      votes = seg_votes.get(s_idx)
      if votes:
        seg["speaker"] = votes.most_common(1)[0][0]
      new_segments.append(seg)

  result["segments"] = new_segments
  if "word_segments" in result and isinstance(result["word_segments"], list):
    all_have_words = all(
        isinstance(seg.get("words"), list) and bool(seg.get("words"))
        for seg in new_segments
    )
    rebuilt_ws: List[Dict[str, Any]] = []
    for seg in new_segments:
      if isinstance(seg.get("words"), list):
        rebuilt_ws.extend(seg["words"])
    if all_have_words or (
        rebuilt_ws and len(rebuilt_ws) >= len(result["word_segments"])
    ):
      result["word_segments"] = rebuilt_ws
    elif result["word_segments"]:
      cursor = 0
      prev_lbl = _map_numeric_speaker_back(
          chosen_spks[0], id_to_orig, speaker_prefix_style
      )
      for w_entry in result["word_segments"]:
        if not isinstance(w_entry, dict):
          continue
        raw_tok = asr_lib._opt_str(w_entry.get("word")).strip()
        tok_pairs = alignment.tokenize_with_display(raw_tok) if raw_tok else []
        n_toks = len(tok_pairs)
        orig_w_spk = _nonempty_speaker(w_entry.get("speaker"))
        if orig_w_spk is not None:
          w_entry.setdefault("acoustic_speaker", orig_w_spk)
        if n_toks > 0 and cursor < len(chosen_spks):
          span_spks = chosen_spks[cursor:min(len(chosen_spks), cursor + n_toks)]
          cursor += n_toks
          maj_num = Counter(span_spks).most_common(1)[0][0]
          prev_lbl = _map_numeric_speaker_back(
              maj_num, id_to_orig, speaker_prefix_style
          )
        w_entry["speaker"] = prev_lbl

  result["diarizers_meta"] = {
      "total_words": len(flat_words),
      "relabeled_words": relabeled,
      "use_locality_gate": use_lg,
  }
  return result


def refine_pyannote(
    annotation: Any,
    words_or_transcript: Any,
    refiner: Optional[llm_lib.DiarizationLMRefiner] = None,
    model_path_or_repo: Optional[str] = configs.DEFAULT_LLM_MODEL_12B,
    gguf_filename: Optional[str] = None,
    backend: str = "auto",
    device: str = "cpu",
    use_locality_gate: Optional[bool] = None,
    quantization: Optional[str] = None,
    n_gpu_layers: Optional[int] = None,
    recording_id: Optional[str] = None,
    language: Optional[str] = None,
) -> types.DiarizedTranscript:
  """Aligns transcript words to a pyannote Annotation and refines with LLM.

  Args:
    annotation: A ``pyannote.core.Annotation``, RTTM path/string, or sequence
      of ``SpeakerTurn`` / ``(start, end, speaker)`` tuples.
    words_or_transcript: ``WordSegment`` list, WhisperX dict, word dict list,
      or turn transcript list.
    refiner: Optional pre-initialized ``DiarizationLMRefiner``.
    model_path_or_repo: DiarizationLM model ID/path when ``refiner`` is None.
    gguf_filename: Optional GGUF filename override.
    backend: LLM backend (``"auto"``, ``"gguf"``, or ``"transformers"``).
    device: Target device (``"cpu"``, ``"cuda:0"``, etc.).
    use_locality_gate: Whether to apply ``LG-TPST`` (True) or ``Raw-TPST``.
    quantization: Optional HF quantization (``"4bit"``, ``"8bit"``, or None).
    n_gpu_layers: Optional ``llama.cpp`` GPU offload layer count.
    recording_id: Optional utterance/recording identifier override.
    language: Optional ISO language code to attach to the transcript.

  Returns:
    A complete ``DiarizedTranscript`` supporting ``to_text()``, ``to_rttm()``,
    ``to_srt()``, ``to_vtt()``, ``to_json()``, and ``to_pyannote_annotation()``.
  """
  turns, resolved_id = _extract_turns_any(
      annotation, recording_id=recording_id
  )
  words = _extract_words_any(words_or_transcript)
  if isinstance(words_or_transcript, dict) and language is None:
    lang_val = words_or_transcript.get("language")
    if lang_val:
      language = str(lang_val)

  if not words:
    dur = max((t.end for t in turns), default=None)
    return types.DiarizedTranscript(
        utterance_id=resolved_id,
        duration_sec=dur,
        language=language,
    )

  acoustic_spks = alignment.assign_speakers(
      words, turns, normalize_speaker_ids=True
  )
  word_strs = [w.word for w in words]
  hyp_text = " ".join(word_strs)
  hyp_spk = " ".join(acoustic_spks)

  active_refiner = _resolve_refiner(
      refiner=refiner,
      model_path_or_repo=model_path_or_repo,
      gguf_filename=gguf_filename,
      backend=backend,
      device=device,
      use_locality_gate=use_locality_gate,
      quantization=quantization,
      n_gpu_layers=n_gpu_layers,
  )
  p_cfg = active_refiner.prompt_config
  use_lg = (
      p_cfg.use_locality_gate
      if use_locality_gate is None
      else bool(use_locality_gate)
  )
  raw_tpst, lg_tpst, _ = active_refiner.refine_utterance(
      hyp_text=hyp_text,
      hyp_spk=hyp_spk,
      utt_id=resolved_id,
      use_locality_gate=use_lg,
  )
  final_spks = (lg_tpst if use_lg else raw_tpst).split()
  if len(final_spks) != len(words):
    final_spks = acoustic_spks

  diarized_words = [
      types.DiarizedWord(
          word=w.word,
          start=w.start,
          end=w.end,
          acoustic_speaker=a_spk,
          speaker=f_spk,
          display_word=w.display_word,
      )
      for w, a_spk, f_spk in zip(words, acoustic_spks, final_spks)
  ]
  before_str = alignment.create_diarized_text(
      word_strs,
      acoustic_spks,
      speaker_prefix=p_cfg.speaker_prefix,
      speaker_suffix=p_cfg.speaker_suffix,
  )
  after_str = alignment.create_diarized_text(
      word_strs,
      final_spks,
      speaker_prefix=p_cfg.speaker_prefix,
      speaker_suffix=p_cfg.speaker_suffix,
  )
  dur_cands = [float(w.end) for w in words] + [float(t.end) for t in turns]
  dur_sec = max(dur_cands) if dur_cands else None
  return types.DiarizedTranscript(
      utterance_id=resolved_id,
      words=diarized_words,
      hyp_text=hyp_text,
      hyp_spk=hyp_spk,
      hyp_spk_llm_raw=raw_tpst,
      hyp_spk_llm=lg_tpst,
      diarized_before_llm=before_str,
      diarized_after_llm=after_str,
      duration_sec=dur_sec,
      word_timestamps_source="external",
      language=language,
  )


def refine_rttm(
    rttm_input: Union[str, os.PathLike],
    words_or_transcript: Any,
    refiner: Optional[llm_lib.DiarizationLMRefiner] = None,
    model_path_or_repo: Optional[str] = configs.DEFAULT_LLM_MODEL_12B,
    gguf_filename: Optional[str] = None,
    backend: str = "auto",
    device: str = "cpu",
    use_locality_gate: Optional[bool] = None,
    quantization: Optional[str] = None,
    n_gpu_layers: Optional[int] = None,
    recording_id: Optional[str] = None,
    language: Optional[str] = None,
) -> types.DiarizedTranscript:
  """Aligns transcript words to an RTTM file/string and refines with LLM."""
  return refine_pyannote(
      annotation=rttm_input,
      words_or_transcript=words_or_transcript,
      refiner=refiner,
      model_path_or_repo=model_path_or_repo,
      gguf_filename=gguf_filename,
      backend=backend,
      device=device,
      use_locality_gate=use_locality_gate,
      quantization=quantization,
      n_gpu_layers=n_gpu_layers,
      recording_id=recording_id,
      language=language,
  )
