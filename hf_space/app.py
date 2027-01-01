"""Gradio 5.50.0 CPU end-to-end audio demo for Diarizers v2.0.0."""

from __future__ import annotations

from collections.abc import Iterator
import gc
import os
import sys
import threading
import time
from typing import Optional, Tuple

import gradio as gr

# Allow running directly from repo checkout or HF Space root
REPO_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src")
)
if os.path.isdir(REPO_SRC) and REPO_SRC not in sys.path:
  sys.path.insert(0, REPO_SRC)

import diarizers  # noqa: E402

PROFILE_LABELS = {
    (
        "fast — FlaxSegment + ECAPA + Gemma-4-E4B-v2 "
        "(~7.6 GiB RAM, 100% Apache-2.0)"
    ): "fast",
    (
        "best-quality — FlaxSegment + FlaxSpeaker-XL-Diar + Qwen3-Align "
        "+ Gemma-4-12B-v1"
    ): "best-quality",
    (
        "max — FlaxSegment + FlaxSpeaker-XL-Diar + ECAPA + Qwen3-Align "
        "+ Gemma-4-12B-v1"
    ): "max",
    (
        "balanced — FlaxSegment + ECAPA + Qwen3-Align + Gemma-4-12B-v1"
    ): "balanced",
    (
        "acoustic-only — FlaxSegment + ECAPA powerset_ward "
        "(<2 GiB RAM, no LLM)"
    ): "acoustic-only",
    (
        "hybrid-scd — FlaxSegment + Whisper-SCD <st> Fusion + "
        "FlaxSpeaker-XL + Gemma-4-E4B-v2"
    ): "hybrid-scd",
    (
        "turn-to-diarize — Whisper-SCD + FlaxSpeaker + Constrained Spectral"
    ): "turn-to-diarize",
    (
        "streaming — Causal FlaxSegment + Online Centroids (<2 GiB RAM)"
    ): "streaming",
}
DEFAULT_PROFILE_LABEL = next(iter(PROFILE_LABELS.keys()))

RTTM_MODE_LABELS = {
    "Hybrid (Overlap-Aware, Recommended)": ("hybrid", True),
    "Hybrid (Non-Overlapping)": ("hybrid", False),
    "Acoustic Stage 2 Only (Overlap-Aware)": ("acoustic", True),
    "Word-Level Turns Only": ("words", True),
}
DEFAULT_RTTM_LABEL = next(iter(RTTM_MODE_LABELS.keys()))

PRESET_LABELS = {
    "Profile Default (Recommended)": None,
    "FlaxSpeaker-XL-Diar-Adapt Auto (powerset_ward)": (
        diarizers.FLAXSPEAKER_XL_DIAR_PRESET
    ),
    "FlaxSpeaker-XL-Diar + ECAPA Fusion (powerset_ward)": (
        diarizers.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET
    ),
    "FlaxSpeaker-V2-Diar Auto (compact powerset_ward)": (
        diarizers.FLAXSPEAKER_V2_DIAR_PRESET
    ),
    "Universal Auto (ECAPA powerset_ward)": diarizers.UNIVERSAL_AUTO_PRESET,
    "FlaxSpeaker-XL Auto (legacy VoxCeleb powerset_ward)": (
        diarizers.FLAXSPEAKER_XL_PRESET
    ),
    "FlaxSpeaker-Large Auto (powerset_ward)": (
        diarizers.FLAXSPEAKER_LARGE_PRESET
    ),
    "Fisher Telephony (2 speakers)": diarizers.FISHER_TELEPHONY_PRESET,
    "Callhome Telephony (2-6 speakers)": diarizers.CALLHOME_TELEPHONY_PRESET,
    "AMI Meeting (3-5 speakers)": diarizers.AMI_MEETING_PRESET,
    "Meeting Multi-Speaker (2-10 speakers)": (
        diarizers.MEETING_MULTISPK_PRESET
    ),
}

EXAMPLE_AUDIO_1 = os.path.join(
    os.path.dirname(__file__), "examples", "example_conversation.wav"
)
EXAMPLE_AUDIO_2 = os.path.join(
    os.path.dirname(__file__), "examples", "example_2_meeting_3spk.wav"
)

_LOCK = threading.Lock()
_ASR_CACHE: dict[str, object] = {}
_ALIGNER_CACHE: dict[str, diarizers.Qwen3ForcedAligner] = {}
_DIARIZER_CACHE: dict[str, object] = {}
_ACTIVE_REFINER_REPO: Optional[str] = None
_ACTIVE_REFINER: Optional[diarizers.DiarizationLMRefiner] = None

LANGUAGE_CHOICES = [
    "Auto-detect",
    "en",
    "zh",
    "ja",
    "es",
    "fr",
    "de",
    "ko",
    "pt",
    "ru",
    "ar",
]


def _get_asr(
    model_name: str,
    language: Optional[str] = None,
    use_scd: bool = False,
) -> object:
  """Caches one WhisperWordASR/WhisperSCDASR per model to stay in 16 GiB."""
  key = f"{'scd' if use_scd else 'std'}:{model_name}"
  if key not in _ASR_CACHE:
    if use_scd:
      _ASR_CACHE[key] = diarizers.WhisperSCDASR(
          model_name_or_path=model_name,
          device="cpu",
          language=language,
      )
    else:
      _ASR_CACHE[key] = diarizers.WhisperWordASR(
          model_name_or_path=model_name,
          device="cpu",
          language=language,
      )
  else:
    _ASR_CACHE[key].language = language  # type: ignore[attr-defined]
  return _ASR_CACHE[key]


def _get_aligner(model_name: str) -> diarizers.Qwen3ForcedAligner:
  if model_name not in _ALIGNER_CACHE:
    _ALIGNER_CACHE[model_name] = diarizers.Qwen3ForcedAligner(
        model_name_or_path=model_name,
        backend="auto",
        device="cpu",
        language=None,
        strict=False,
    )
  return _ALIGNER_CACHE[model_name]


def _get_diarizer(
    profile_key: str,
    preset_label: str,
) -> object:
  override = PRESET_LABELS.get(preset_label)
  prof = diarizers.resolve_pipeline_profile(profile_key)
  preset = override if override is not None else prof.diarization
  cache_key = f"{preset.name}:{preset.diarization_mode}"
  if cache_key not in _DIARIZER_CACHE:
    if preset.diarization_mode == "turn_to_diarize":
      _DIARIZER_CACHE[cache_key] = diarizers.TurnToDiarizeDiarizer(
          preset=preset,
          device="cpu",
      )
    elif preset.diarization_mode == "streaming":
      _DIARIZER_CACHE[cache_key] = diarizers.StreamingDiarizer(
          segmentation_model=preset.segmentation_model,
          encoder_name=preset.encoder_name,
          device="cpu",
      )
    else:
      _DIARIZER_CACHE[cache_key] = diarizers.ECAPASpectralDiarizer(
          preset=preset,
          device="cpu",
      )
  return _DIARIZER_CACHE[cache_key]


def _get_refiner(
    repo_id: str,
    use_lg_tpst: bool,
) -> diarizers.DiarizationLMRefiner:
  """Loads one active GGUF model at a time so 16 GiB RAM machines stay safe."""
  global _ACTIVE_REFINER, _ACTIVE_REFINER_REPO
  p_cfg = diarizers.PromptConfig(use_locality_gate=bool(use_lg_tpst))
  if _ACTIVE_REFINER is not None and _ACTIVE_REFINER_REPO == repo_id:
    _ACTIVE_REFINER.prompt_config = p_cfg
    return _ACTIVE_REFINER
  if _ACTIVE_REFINER is not None:
    _ACTIVE_REFINER = None
    _ACTIVE_REFINER_REPO = None
    gc.collect()
  n_threads = max(2, min(8, os.cpu_count() or 4))
  _ACTIVE_REFINER = diarizers.DiarizationLMRefiner(
      model_path_or_repo=repo_id,
      backend="gguf",
      n_ctx=4096,
      n_threads=n_threads,
      prompt_config=p_cfg,
  )
  _ACTIVE_REFINER_REPO = repo_id
  return _ACTIVE_REFINER


def run_audio_pipeline(
    audio_path: str,
    profile_label: str,
    asr_model_name: str,
    preset_label: str,
    num_speakers: int,
    use_lg_tpst: bool = True,
    use_word_aligner: bool = False,
    rttm_mode_label: str = DEFAULT_RTTM_LABEL,
    language_choice: str = "Auto-detect",
    preserve_punctuation: bool = True,
) -> Iterator[Tuple[str, str, str, str, str]]:
  """Runs end-to-end Whisper ASR, optional Aligner, Diarizer, and LLM."""
  if not audio_path:
    yield (
        "Please upload, record, or click an example audio file.",
        "",
        "",
        "",
        "",
    )
    return

  profile_key = PROFILE_LABELS.get(profile_label, "fast")
  prof = diarizers.resolve_pipeline_profile(profile_key)
  rttm_mode, allow_overlap = RTTM_MODE_LABELS.get(
      rttm_mode_label, ("hybrid", True)
  )
  eff_lang = (
      None
      if not language_choice or language_choice == "Auto-detect"
      else language_choice
  )

  with _LOCK:
    t0 = time.time()
    use_scd_asr = (
        getattr(prof, "asr_backend", None) == "whisper-scd"
        or "whisper-scd" in asr_model_name.lower()
        or asr_model_name.lower().endswith("-scd")
    )
    eff_asr_model = (
        prof.asr_model
        if (use_scd_asr and "scd" not in asr_model_name.lower())
        else asr_model_name
    )
    yield (
        f"[Stage 1/3] Running {'Whisper-SCD' if use_scd_asr else 'Whisper'} "
        f"ASR ({eff_asr_model})...",
        "",
        "",
        "",
        "",
    )
    asr_backend = _get_asr(
        eff_asr_model, language=eff_lang, use_scd=use_scd_asr
    )
    word_segments = asr_backend(audio_path)  # type: ignore[operator]
    detected_lang = getattr(asr_backend, "last_detected_language", eff_lang)
    scd_events = list(getattr(asr_backend, "last_scd_events", []) or [])
    t_asr = time.time() - t0
    if not word_segments:
      yield (
          "No speech words detected in the audio file.",
          "",
          "",
          "",
          "",
      )
      return

    used_aligner = False
    t_align = 0.0
    if use_word_aligner:
      t_al0 = time.time()
      aligner_id = prof.word_aligner or diarizers.DEFAULT_FORCED_ALIGNER_MODEL
      yield (
          f"[Stage 1.5/3] Refining {len(word_segments)} word timestamps "
          f"with {aligner_id}...",
          "",
          "",
          "",
          "",
      )
      aligner = _get_aligner(aligner_id)
      word_segments = aligner(
          audio_path, word_segments, language=detected_lang
      )
      used_aligner = bool(aligner.last_alignment_applied)
      t_align = time.time() - t_al0

    diarizer_backend = _get_diarizer(profile_key, preset_label)
    t1 = time.time()
    diar_preset_name = getattr(
        getattr(diarizer_backend, "preset", None), "name", profile_key
    )
    diar_mode_name = getattr(
        getattr(diarizer_backend, "preset", None),
        "diarization_mode",
        profile_key,
    )
    yield (
        f"[Stage 2/3] ASR finished in {t_asr:.1f}s "
        f"({len(word_segments)} words). Running {diar_preset_name}"
        f" ({diar_mode_name})...",
        "",
        "",
        "",
        "",
    )
    n_spk = int(num_speakers) if int(num_speakers) > 0 else None
    if isinstance(diarizer_backend, diarizers.TurnToDiarizeDiarizer):
      turns = diarizer_backend(
          audio_path,
          num_speakers=n_spk,
          scd_events=scd_events if scd_events else None,
      )
    else:
      turns = diarizer_backend(audio_path, num_speakers=n_spk)
    t_diar = time.time() - t1

    raw_probs = getattr(diarizer_backend, "last_raw_frame_probs", None)
    smooth_probs = getattr(diarizer_backend, "last_frame_probs", None)
    frame_dt = float(getattr(diarizer_backend, "last_frame_dt", 10.0 / 295.0))
    dur_sec = getattr(diarizer_backend, "last_duration_sec", None)
    stage3_probs = raw_probs if (used_aligner and raw_probs is not None) else (
        smooth_probs if smooth_probs is not None else raw_probs
    )
    if (
        stage3_probs is not None
        and scd_events
        and not isinstance(
            diarizer_backend, diarizers.TurnToDiarizeDiarizer
        )
    ):
      ac_scd = getattr(diarizer_backend, "last_scd_probs", None)
      stage3_probs = diarizers.fuse_powerset_with_scd(
          stage3_probs,
          frame_dt=frame_dt,
          scd_events=scd_events,
          acoustic_scd_probs=ac_scd,
      )
    spk_to_col = {}
    if stage3_probs is not None:
      acoustic_spks, spk_to_col = (
          diarizers.assign_speakers_from_probs_with_map(
              word_segments, stage3_probs, frame_dt=frame_dt
          )
      )
    else:
      acoustic_spks = diarizers.assign_speakers(word_segments, turns)
    rttm_probs = raw_probs if raw_probs is not None else smooth_probs

    words_list = [w.word for w in word_segments]
    words_str = " ".join(words_list)
    hyp_spk_str = " ".join(acoustic_spks)
    before_llm_norm = diarizers.create_diarized_text(words_list, acoustic_spks)

    diar_words_pre = [
        diarizers.DiarizedWord(
            word=w.word,
            start=w.start,
            end=w.end,
            acoustic_speaker=s,
            speaker=s,
            display_word=w.display_word,
        )
        for w, s in zip(word_segments, acoustic_spks)
    ]
    dt_pre = diarizers.DiarizedTranscript(
        utterance_id="recording",
        words=diar_words_pre,
        hyp_text=words_str,
        hyp_spk=hyp_spk_str,
        hyp_spk_llm_raw=hyp_spk_str,
        hyp_spk_llm=hyp_spk_str,
        diarized_before_llm=before_llm_norm,
        diarized_after_llm=before_llm_norm,
        duration_sec=dur_sec,
        frame_probs=rttm_probs,
        frame_dt=frame_dt,
        speaker_to_col=spk_to_col,
        word_timestamps_source=(
            "qwen3_forced_aligner" if used_aligner else "asr"
        ),
        language=detected_lang,
    )
    before_llm_text = dt_pre.to_text(
        use_llm_speaker=False, preserve_punctuation=preserve_punctuation
    )
    pre_rttm = dt_pre.to_rttm(mode=rttm_mode, allow_overlap=allow_overlap)
    pre_srt = dt_pre.to_srt(preserve_punctuation=preserve_punctuation)
    lang_tag = f" | Lang: {detected_lang}" if detected_lang else ""

    if not prof.llm_model_or_path:
      status = (
          f"Done in {t_asr + t_align + t_diar:.1f}s (ASR: {t_asr:.1f}s, "
          f"Diarization: {t_diar:.1f}s) | Profile: {prof.name}{lang_tag} | "
          f"Words: {len(word_segments)} | Speakers: {len(set(acoustic_spks))}"
      )
      yield (
          status,
          before_llm_text,
          before_llm_text,
          pre_rttm,
          pre_srt,
      )
      return

    mode_str = "LG-TPST" if use_lg_tpst else "Raw-TPST"
    yield (
        f"[Stage 3/3] Acoustic frontend finished in "
        f"{t_asr + t_align + t_diar:.1f}s. Running {prof.llm_model_or_path} "
        f"(Q4_K_M GGUF) + {mode_str}...",
        before_llm_text,
        f"Running {prof.llm_model_or_path} on CPU...",
        pre_rttm,
        pre_srt,
    )

    t2 = time.time()
    refiner = _get_refiner(prof.llm_model_or_path, use_lg_tpst)
    raw_llm_spk, lg_llm_spk, _ = refiner.refine_utterance(
        words_str, hyp_spk_str
    )
    t_llm = time.time() - t2
    chosen_spk_str = lg_llm_spk if use_lg_tpst else raw_llm_spk
    final_spks = chosen_spk_str.split()
    after_llm_norm = diarizers.create_diarized_text(words_list, final_spks)

    diar_words_post = [
        diarizers.DiarizedWord(
            word=w.word,
            start=w.start,
            end=w.end,
            acoustic_speaker=ac_s,
            speaker=fn_s,
            display_word=w.display_word,
        )
        for w, ac_s, fn_s in zip(word_segments, acoustic_spks, final_spks)
    ]
    dt_post = diarizers.DiarizedTranscript(
        utterance_id="recording",
        words=diar_words_post,
        hyp_text=words_str,
        hyp_spk=hyp_spk_str,
        hyp_spk_llm_raw=raw_llm_spk,
        hyp_spk_llm=chosen_spk_str,
        diarized_before_llm=before_llm_norm,
        diarized_after_llm=after_llm_norm,
        duration_sec=dur_sec,
        frame_probs=rttm_probs,
        frame_dt=frame_dt,
        speaker_to_col=spk_to_col,
        word_timestamps_source=(
            "qwen3_forced_aligner" if used_aligner else "asr"
        ),
        language=detected_lang,
    )
    after_llm_text = dt_post.to_text(
        use_llm_speaker=True, preserve_punctuation=preserve_punctuation
    )
    changed = sum(1 for a, b in zip(acoustic_spks, final_spks) if a != b)
    total_t = t_asr + t_align + t_diar + t_llm
    al_tag = f", Aligner: {t_align:.1f}s" if used_aligner else ""
    status = (
        f"Completed in {total_t:.1f}s (ASR: {t_asr:.1f}s{al_tag}, "
        f"Diarization: {t_diar:.1f}s, DiarizationLM: {t_llm:.1f}s) | "
        f"Profile: {prof.name}{lang_tag} | Words: {len(word_segments)} | "
        f"Speakers: {len(set(final_spks))} | "
        f"Relabeled: {changed}/{len(word_segments)} ({mode_str})"
    )
    yield (
        status,
        before_llm_text,
        after_llm_text,
        dt_post.to_rttm(mode=rttm_mode, allow_overlap=allow_overlap),
        dt_post.to_srt(preserve_punctuation=preserve_punctuation),
    )


def build_demo() -> gr.Blocks:
  """Builds the Gradio Blocks interface for Diarizers v2.0.0."""
  with gr.Blocks(
      title="Diarizers v2.0.0 — 100% Apache-2.0 ASR + Diarization + LLM"
  ) as demo:
    gr.Markdown(
        "# 🎙️ Diarizers v2.0.0 — 100% Apache-2.0 Zero-Token ASR, "
        "FlaxSegment, Turn-to-Diarize, Streaming & DiarizationLM\n"
        "> End-to-end multilingual Apache-2.0 audio pipeline combining "
        "**Whisper / Faster-Whisper / Whisper-SCD** + "
        "**`Qwen3-ForcedAligner-0.6B`** + **`FlaxSegment`** (50 Hz zero-token "
        "offline & causal segmentation) + "
        "**[`FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker) / "
        "`ECAPA-TDNN`** + **`Turn-to-Diarize`** / **`StreamingDiarizer`** + "
        "**[`DiarizationLM-Gemma-4-12B-v1`]"
        "(https://huggingface.co/diarizers-community/"
        "DiarizationLM-Gemma-4-12B-v1)** / "
        "**[`E4B-v2`](https://huggingface.co/diarizers-community/"
        "DiarizationLM-Gemma-4-E4B-v2)** + **Overlap-Aware Hybrid RTTM**.\n>\n"
        "> 📦 **GitHub**: [`diarizers-community/diarizers`]"
        "(https://github.com/diarizers-community/diarizers) "
        "| **PyPI**: `pip install -U diarizers` "
        "| 💬 **Text-only DiarizationLM GGUF Demo**: "
        "[`spaces/diarizers-community/DiarizationLM-GGUF`]"
        "(https://huggingface.co/spaces/diarizers-community/"
        "DiarizationLM-GGUF)"
    )

    with gr.Row():
      with gr.Column(scale=1):
        audio_in = gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            value=(
                EXAMPLE_AUDIO_1
                if os.path.isfile(EXAMPLE_AUDIO_1)
                else None
            ),
            label=(
                "1. Input Conversation Audio/Video "
                "(.wav / .mp3 / .m4a / .mp4 / .flac / .ogg)"
            ),
        )
        profile_dd = gr.Dropdown(
            choices=list(PROFILE_LABELS.keys()),
            value=DEFAULT_PROFILE_LABEL,
            label="2. Pipeline Quality / Speed Profile",
        )
        asr_dd = gr.Dropdown(
            choices=[
                "openai/whisper-base.en",
                "openai/whisper-small.en",
                "openai/whisper-large-v3-turbo",
                "diarizers-community/whisper-small-scd",
            ],
            value="openai/whisper-base.en",
            label=(
                "3. Stage 1: Whisper / Whisper-SCD ASR Model "
                "(`whisper-small-scd` auto-used for hybrid-scd/t2d)"
            ),
        )
        lang_dd = gr.Dropdown(
            choices=LANGUAGE_CHOICES,
            value="Auto-detect",
            label="4. Language (Auto-detect propagates to Forced Aligner)",
        )
        preset_dd = gr.Dropdown(
            choices=list(PRESET_LABELS.keys()),
            value="Profile Default (Recommended)",
            label="5. Stage 2: Optional Acoustic Preset Override",
        )
        num_spk_slider = gr.Slider(
            minimum=0,
            maximum=10,
            step=1,
            value=2,
            label="6. Known Speaker Count (0 = Auto-detect 1..10 speakers)",
        )
        use_lg = gr.Checkbox(
            value=True,
            label="Enable Locality-Gated Speaker Transfer (LG-TPST)",
        )
        keep_punct = gr.Checkbox(
            value=True,
            label="Preserve Capitalization & Punctuation in Output",
        )
        use_aligner = gr.Checkbox(
            value=False,
            label=(
                "Enable Qwen3-ForcedAligner-0.6B "
                "(requires qwen-asr or audiocpp_cli)"
            ),
        )
        rttm_mode_dd = gr.Dropdown(
            choices=list(RTTM_MODE_LABELS.keys()),
            value=DEFAULT_RTTM_LABEL,
            label="7. RTTM Export Mode (Overlap-Aware Hybrid Default)",
        )
        run_audio_btn = gr.Button(
            "Run End-to-End Audio Pipeline", variant="primary"
        )

      with gr.Column(scale=1):
        out_status = gr.Textbox(
            label="Pipeline Status & Diagnostics", lines=2
        )
        out_before_llm = gr.Textbox(
            label="Before DiarizationLM (Acoustic powerset_ward Baseline)",
            lines=5,
        )
        out_after_llm = gr.Textbox(
            label="After DiarizationLM (Refined Transcript)",
            lines=5,
        )
        out_rttm = gr.Textbox(label="NIST RTTM Output", lines=5)
        out_srt = gr.Textbox(label="SRT Subtitles", lines=5)

    example_rows = []
    labels_list = list(PROFILE_LABELS.keys())
    if os.path.isfile(EXAMPLE_AUDIO_1):
      example_rows.append([
          EXAMPLE_AUDIO_1,
          labels_list[1],  # best-quality
          "openai/whisper-base.en",
          "Profile Default (Recommended)",
          2,
          True,
          False,
          DEFAULT_RTTM_LABEL,
          "Auto-detect",
          True,
      ])
    if os.path.isfile(EXAMPLE_AUDIO_2):
      example_rows.append([
          EXAMPLE_AUDIO_2,
          labels_list[2],  # max (FlaxSpeaker-XL + ECAPA)
          "openai/whisper-base.en",
          "Profile Default (Recommended)",
          3,
          True,
          False,
          DEFAULT_RTTM_LABEL,
          "Auto-detect",
          True,
      ])
    if example_rows:
      gr.Examples(
          examples=example_rows,
          inputs=[
              audio_in,
              profile_dd,
              asr_dd,
              preset_dd,
              num_spk_slider,
              use_lg,
              use_aligner,
              rttm_mode_dd,
              lang_dd,
              keep_punct,
          ],
      )

    run_audio_btn.click(
        fn=run_audio_pipeline,
        inputs=[
            audio_in,
            profile_dd,
            asr_dd,
            preset_dd,
            num_spk_slider,
            use_lg,
            use_aligner,
            rttm_mode_dd,
            lang_dd,
            keep_punct,
        ],
        outputs=[
            out_status,
            out_before_llm,
            out_after_llm,
            out_rttm,
            out_srt,
        ],
    )

  return demo


if __name__ == "__main__":
  app = build_demo()
  app.queue(max_size=3).launch()
