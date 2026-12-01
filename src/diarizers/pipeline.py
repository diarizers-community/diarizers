"""Unified 4-stage ASR + Diarization + Alignment + DiarizationLM Pipeline."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from diarizers import alignment
from diarizers import asr as asr_lib
from diarizers import configs
from diarizers import diarization as diar_lib
from diarizers import forced_alignment
from diarizers import llm as llm_lib
from diarizers import types

_UNSET: Any = object()


def _is_valid_probs(arr: Any) -> bool:
  """Returns True when ``arr`` is a non-empty 2D frame-probability array."""
  return (
      arr is not None
      and isinstance(arr, np.ndarray)
      and arr.ndim == 2
      and arr.shape[0] > 0
      and arr.shape[1] >= 1
  )


class DiarizersPipeline:
  """End-to-end ASR, Forced Alignment, Diarization, and DiarizationLM."""

  def __init__(
      self,
      asr_backend: Optional[Callable[..., List[types.WordSegment]]] = None,
      diarizer_backend: Optional[Callable[..., List[types.SpeakerTurn]]] = None,
      llm_refiner: Optional[llm_lib.DiarizationLMRefiner] = None,
      prompt_config: Optional[configs.PromptConfig] = None,
      asr: Optional[Callable[..., List[types.WordSegment]]] = None,
      diarizer: Optional[Callable[..., List[types.SpeakerTurn]]] = None,
      use_locality_gate: Optional[bool] = None,
      word_aligner: Optional[Callable[..., List[types.WordSegment]]] = None,
  ):
    self.asr_backend = asr_backend or asr or asr_lib.WhisperWordASR()
    self.word_aligner = word_aligner
    self.diarizer_backend = (
        diarizer_backend or diarizer or diar_lib.ECAPASpectralDiarizer()
    )
    if prompt_config is None:
      if use_locality_gate is not None:
        base_cfg = (
            llm_refiner.prompt_config
            if llm_refiner is not None
            else configs.DEFAULT_PROMPT_CONFIG
        )
        prompt_config = dataclasses.replace(
            base_cfg, use_locality_gate=use_locality_gate
        )
      elif llm_refiner is not None:
        prompt_config = llm_refiner.prompt_config
      else:
        prompt_config = configs.DEFAULT_PROMPT_CONFIG
    elif use_locality_gate is not None:
      prompt_config = dataclasses.replace(
          prompt_config, use_locality_gate=use_locality_gate
      )
    self.llm_refiner = llm_refiner
    self.prompt_config = prompt_config
    if self.llm_refiner is not None:
      self.llm_refiner.prompt_config = self.prompt_config

  @classmethod
  def from_pretrained(
      cls,
      asr_model: Any = _UNSET,
      diarizer_preset: Any = _UNSET,
      segmentation_model: Optional[str] = "default",
      llm_model_or_path: Any = _UNSET,
      llm_gguf_filename: Optional[str] = None,
      llm_backend: str = "auto",
      device: str = "cpu",
      use_locality_gate: Any = _UNSET,
      profile: str = "best-quality",
      word_aligner: Any = _UNSET,
      word_aligner_backend: str = "auto",
      word_aligner_gguf_path: Optional[str] = None,
      audiocpp_cli_path: Optional[str] = None,
      language: str = "en",
  ) -> "DiarizersPipeline":
    """Constructs a complete DiarizersPipeline from open-source checkpoints."""
    prof = configs.resolve_pipeline_profile(profile)
    resolved_asr = (
        prof.asr_model if asr_model is _UNSET else str(asr_model)
    )
    resolved_preset = (
        prof.diarization if diarizer_preset is _UNSET else diarizer_preset
    )
    if llm_model_or_path is _UNSET:
      resolved_llm = prof.llm_model_or_path
    elif (
        llm_model_or_path is None
        or str(llm_model_or_path).strip().lower() in ("", "none", "off")
    ):
      resolved_llm = None
    else:
      resolved_llm = str(llm_model_or_path)
    resolved_lg = (
        prof.use_locality_gate
        if use_locality_gate is _UNSET
        else bool(use_locality_gate)
    )

    aligner_engine: Optional[Callable[..., List[types.WordSegment]]] = None
    aligner_spec: Optional[str] = None
    aligner_strict = False
    if word_aligner is _UNSET:
      aligner_spec = prof.word_aligner
      aligner_strict = False
    elif word_aligner is None:
      aligner_spec = None
    elif callable(word_aligner):
      aligner_engine = word_aligner
    else:
      raw_al = str(word_aligner).strip()
      if raw_al.lower() in ("", "none", "off", "false"):
        aligner_spec = None
      elif raw_al.lower() in ("qwen3", "default", "true", "on", "auto"):
        aligner_spec = configs.DEFAULT_FORCED_ALIGNER_MODEL
        aligner_strict = True
      else:
        aligner_spec = raw_al
        aligner_strict = True

    if aligner_engine is None and aligner_spec is not None:
      aligner_engine = forced_alignment.Qwen3ForcedAligner(
          model_name_or_path=aligner_spec,
          backend=word_aligner_backend,
          device=device,
          language=language,
          gguf_path=word_aligner_gguf_path,
          audiocpp_cli_path=audiocpp_cli_path,
          strict=aligner_strict,
      )

    asr_engine = asr_lib.WhisperWordASR(
        model_name_or_path=resolved_asr, device=device, language=language
    )
    diar_engine = diar_lib.ECAPASpectralDiarizer(
        preset=resolved_preset,
        device=device,
        segmentation_model=segmentation_model,
    )
    p_cfg = configs.PromptConfig(use_locality_gate=resolved_lg)
    refiner = (
        llm_lib.DiarizationLMRefiner(
            model_path_or_repo=resolved_llm,
            gguf_filename=llm_gguf_filename,
            backend=llm_backend,
            prompt_config=p_cfg,
            device=device,
        )
        if resolved_llm
        else None
    )
    return cls(
        asr_backend=asr_engine,
        diarizer_backend=diar_engine,
        llm_refiner=refiner,
        prompt_config=p_cfg,
        word_aligner=aligner_engine,
    )

  @classmethod
  def from_profile(
      cls,
      profile: str = "best-quality",
      **kwargs: Any,
  ) -> "DiarizersPipeline":
    """Constructs a DiarizersPipeline from a named profile ('best-quality')."""
    return cls.from_pretrained(profile=profile, **kwargs)

  def __call__(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
      utterance_id: str = "audio",
      num_speakers: Optional[int] = None,
      precomputed_words: Optional[Sequence[types.WordSegment]] = None,
      precomputed_turns: Optional[Sequence[types.SpeakerTurn]] = None,
  ) -> types.DiarizedTranscript:
    """Executes ASR, Forced Alignment, Diarization, Alignment, and LLM."""
    # Stage 1: Word-timestamped ASR
    if precomputed_words is not None:
      words = list(precomputed_words)
    else:
      words = self.asr_backend(audio_input)

    # Stage 1.5: Offline Word-Level Forced Alignment (optional, profile-driven)
    used_forced_aligner = False
    if self.word_aligner is not None and words:
      words = self.word_aligner(audio_input, words)
      used_forced_aligner = bool(
          getattr(self.word_aligner, "last_alignment_applied", True)
      )

    # Stage 2: Acoustic Speaker Diarization
    if precomputed_turns is not None:
      turns = list(precomputed_turns)
    else:
      turns = self.diarizer_backend(audio_input, num_speakers=num_speakers)

    # Stage 3: Word-Speaker Alignment
    # Use unsmoothed raw probabilities when exact forced-aligned word
    # timestamps are available; otherwise use temporally smoothed probs.
    raw_probs = (
        getattr(self.diarizer_backend, "last_raw_frame_probs", None)
        if precomputed_turns is None
        else None
    )
    smoothed_probs = (
        getattr(self.diarizer_backend, "last_frame_probs", None)
        if precomputed_turns is None
        else None
    )
    frame_dt = float(
        getattr(self.diarizer_backend, "last_frame_dt", 10.0 / 295.0)
    )
    dur_sec = (
        getattr(self.diarizer_backend, "last_duration_sec", None)
        if precomputed_turns is None
        else None
    )

    if used_forced_aligner and _is_valid_probs(raw_probs):
      stage3_probs = raw_probs
    elif _is_valid_probs(smoothed_probs):
      stage3_probs = smoothed_probs
    elif _is_valid_probs(raw_probs):
      stage3_probs = raw_probs
    else:
      stage3_probs = None

    spk_to_col: Optional[dict] = None
    if stage3_probs is not None:
      acoustic_spks, spk_to_col = alignment.assign_speakers_from_probs_with_map(
          words,
          stage3_probs,
          frame_dt=frame_dt,
          normalize_speaker_ids=True,
      )
    else:
      acoustic_spks = alignment.assign_speakers(
          words, turns, normalize_speaker_ids=True
      )
    rttm_probs = (
        raw_probs
        if _is_valid_probs(raw_probs)
        else (smoothed_probs if _is_valid_probs(smoothed_probs) else None)
    )

    word_strs = [w.word for w in words]
    hyp_text = " ".join(word_strs)
    hyp_spk = " ".join(acoustic_spks)

    # Stage 4: DiarizationLM Post-Processing + LG-TPST
    if self.llm_refiner is not None and word_strs:
      raw_tpst, lg_tpst, _ = self.llm_refiner.refine_utterance(
          hyp_text=hyp_text,
          hyp_spk=hyp_spk,
          utt_id=utterance_id,
      )
    else:
      raw_tpst = hyp_spk
      lg_tpst = hyp_spk

    active_tpst = (
        lg_tpst if self.prompt_config.use_locality_gate else raw_tpst
    )
    final_spks = active_tpst.split()
    if len(final_spks) != len(words):
      final_spks = acoustic_spks

    diarized_words = [
        types.DiarizedWord(
            word=w.word,
            start=w.start,
            end=w.end,
            acoustic_speaker=a_spk,
            speaker=f_spk,
        )
        for w, a_spk, f_spk in zip(words, acoustic_spks, final_spks)
    ]

    before_llm_str = alignment.create_diarized_text(
        word_strs,
        acoustic_spks,
        speaker_prefix=self.prompt_config.speaker_prefix,
        speaker_suffix=self.prompt_config.speaker_suffix,
    )
    after_llm_str = alignment.create_diarized_text(
        word_strs,
        final_spks,
        speaker_prefix=self.prompt_config.speaker_prefix,
        speaker_suffix=self.prompt_config.speaker_suffix,
    )

    return types.DiarizedTranscript(
        utterance_id=utterance_id,
        words=diarized_words,
        hyp_text=hyp_text,
        hyp_spk=hyp_spk,
        hyp_spk_llm_raw=raw_tpst,
        hyp_spk_llm=lg_tpst,
        diarized_before_llm=before_llm_str,
        diarized_after_llm=after_llm_str,
        duration_sec=float(dur_sec) if dur_sec is not None else None,
        frame_probs=rttm_probs,
        frame_dt=frame_dt,
        speaker_to_col=spk_to_col,
        word_timestamps_source=(
            "qwen3_forced_aligner" if used_forced_aligner else "asr"
        ),
    )


DiarizationPipeline = DiarizersPipeline
Pipeline = DiarizersPipeline
