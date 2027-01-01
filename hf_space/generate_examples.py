"""Precomputes Diarizers v2.0.0 multi-profile example outputs (Zero-Token)."""

import json
import os
import sys
import time
from typing import Dict, List, Optional

REPO_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src")
)
if os.path.isdir(REPO_SRC) and REPO_SRC not in sys.path:
  sys.path.insert(0, REPO_SRC)

import diarizers  # noqa: E402

LOCAL_GGUF_DIR = os.environ.get(
    "DIARIZERS_LOCAL_GGUF_DIR", "/tmp/diarizers_research/gguf"
)


def _resolve_model_source(repo_id: str) -> str:
  fname = diarizers.resolve_default_gguf_filename(repo_id)
  cand = os.path.join(LOCAL_GGUF_DIR, fname)
  if os.path.isfile(cand):
    return cand
  return repo_id


def _build_profile_entry(
    ex_id: str,
    word_segments: list,
    t_asr: float,
    ac_spks: list,
    t_diar: float,
    refiner: Optional[diarizers.DiarizationLMRefiner],
    scd_events: Optional[List[float]] = None,
) -> dict:
  words_list = [w.word for w in word_segments]
  words_str = " ".join(words_list)
  hyp_spk_str = " ".join(ac_spks)
  before_text = diarizers.create_diarized_text(words_list, ac_spks)

  if refiner is not None:
    t2 = time.time()
    raw_llm_spk, lg_llm_spk, _ = refiner.refine_utterance(
        words_str, hyp_spk_str
    )
    t_llm = time.time() - t2
    raw_spks = raw_llm_spk.split()
    lg_spks = lg_llm_spk.split()
  else:
    t_llm = 0.0
    raw_llm_spk = hyp_spk_str
    lg_llm_spk = hyp_spk_str
    raw_spks = list(ac_spks)
    lg_spks = list(ac_spks)

  after_lg_text = diarizers.create_diarized_text(words_list, lg_spks)
  after_raw_text = diarizers.create_diarized_text(words_list, raw_spks)

  diar_words_pre = [
      diarizers.DiarizedWord(
          word=w.word,
          start=w.start,
          end=w.end,
          acoustic_speaker=s,
          speaker=s,
          display_word=w.display_word,
      )
      for w, s in zip(word_segments, ac_spks)
  ]
  dt_pre = diarizers.DiarizedTranscript(
      utterance_id=ex_id,
      words=diar_words_pre,
      hyp_text=words_str,
      hyp_spk=hyp_spk_str,
      hyp_spk_llm_raw=hyp_spk_str,
      hyp_spk_llm=hyp_spk_str,
      diarized_before_llm=before_text,
      diarized_after_llm=before_text,
  )

  diar_words_post = [
      diarizers.DiarizedWord(
          word=w.word,
          start=w.start,
          end=w.end,
          acoustic_speaker=ac_s,
          speaker=fn_s,
          display_word=w.display_word,
      )
      for w, ac_s, fn_s in zip(word_segments, ac_spks, lg_spks)
  ]
  dt_post = diarizers.DiarizedTranscript(
      utterance_id=ex_id,
      words=diar_words_post,
      hyp_text=words_str,
      hyp_spk=hyp_spk_str,
      hyp_spk_llm_raw=raw_llm_spk,
      hyp_spk_llm=lg_llm_spk,
      diarized_before_llm=before_text,
      diarized_after_llm=after_lg_text,
  )
  changed = sum(1 for a, b in zip(ac_spks, lg_spks) if a != b)
  out = {
      "timings": {
          "asr_sec": round(t_asr, 2),
          "diar_sec": round(t_diar, 2),
          "llm_sec": round(t_llm, 2),
          "total_sec": round(t_asr + t_diar + t_llm, 2),
      },
      "detected_speakers": len(set(lg_spks)),
      "relabeled_words": changed,
      "words": [
          {
              "word": w.display_word or w.word,
              "start": round(w.start, 3),
              "end": round(w.end, 3),
              "acoustic_speaker": ac_s,
              "raw_llm_speaker": r_s,
              "llm_speaker": fn_s,
          }
          for w, ac_s, r_s, fn_s in zip(
              word_segments, ac_spks, raw_spks, lg_spks
          )
      ],
      "before_llm_text": before_text,
      "after_llm_text": after_lg_text,
      "after_raw_text": after_raw_text,
      "rttm_before": dt_pre.to_rttm(),
      "srt_before": dt_pre.to_srt(),
      "rttm_after": dt_post.to_rttm(),
      "srt_after": dt_post.to_srt(),
  }
  if scd_events is not None:
    out["scd_events"] = [round(float(t), 3) for t in scd_events]
  return out


def _assign_from_diarizer(diarizer_obj, word_segments, turns) -> list:
  probs = getattr(diarizer_obj, "last_frame_probs", None)
  if probs is not None:
    return diarizers.assign_speakers_from_probs(
        word_segments, probs, diarizer_obj.last_frame_dt
    )
  return diarizers.assign_speakers(word_segments, turns)


def process_example(
    ex_id: str,
    title: str,
    description: str,
    rel_wav_path: str,
    default_profile: str,
    preset_name: str,
    num_speakers: int,
    asr_model_name: str,
    asr_engine: diarizers.WhisperWordASR,
    scd_asr_engine: diarizers.WhisperSCDASR,
    ecapa_diarizer: diarizers.ECAPASpectralDiarizer,
    flax_diarizer: diarizers.ECAPASpectralDiarizer,
    fusion_diarizer: diarizers.ECAPASpectralDiarizer,
    t2d_diarizer: diarizers.TurnToDiarizeDiarizer,
    stream_diarizer: diarizers.StreamingDiarizer,
    ref_e4b: diarizers.DiarizationLMRefiner,
    ref_12b: diarizers.DiarizationLMRefiner,
) -> dict:
  """Computes real v2.0.0 outputs across all 8 Apache-2.0 profiles."""
  base_dir = os.path.dirname(os.path.abspath(__file__))
  wav_path = os.path.join(base_dir, rel_wav_path)
  n_spk = num_speakers if num_speakers > 0 else None

  t0 = time.time()
  word_segments = asr_engine(wav_path)
  t_asr = time.time() - t0

  t0_scd = time.time()
  scd_words = scd_asr_engine(wav_path)
  t_scd_asr = time.time() - t0_scd
  scd_events = list(getattr(scd_asr_engine, "last_scd_events", []) or [])
  scd_times = [ev.time_sec for ev in scd_events]

  t1 = time.time()
  turns_ecapa = ecapa_diarizer(wav_path, num_speakers=n_spk)
  t_ecapa = time.time() - t1
  ac_ecapa = _assign_from_diarizer(ecapa_diarizer, word_segments, turns_ecapa)

  t2 = time.time()
  turns_flax = flax_diarizer(wav_path, num_speakers=n_spk)
  t_flax = time.time() - t2
  ac_flax = _assign_from_diarizer(flax_diarizer, word_segments, turns_flax)

  t3 = time.time()
  turns_fusion = fusion_diarizer(wav_path, num_speakers=n_spk)
  t_fusion = time.time() - t3
  ac_fusion = _assign_from_diarizer(
      fusion_diarizer, word_segments, turns_fusion
  )

  # Hybrid-SCD: fuse FlaxSegment+FlaxSpeaker-XL posteriors with <st> boundaries
  t_hyb0 = time.time()
  if flax_diarizer.last_frame_probs is not None and scd_events:
    fused_probs = diarizers.fuse_powerset_with_scd(
        flax_diarizer.last_frame_probs,
        frame_dt=flax_diarizer.last_frame_dt,
        scd_events=scd_events,
        acoustic_scd_probs=getattr(flax_diarizer, "last_scd_probs", None),
    )
    ac_hybrid = diarizers.assign_speakers_from_probs(
        scd_words, fused_probs, flax_diarizer.last_frame_dt
    )
  else:
    ac_hybrid = _assign_from_diarizer(flax_diarizer, scd_words, turns_flax)
  t_hybrid = t_flax + (time.time() - t_hyb0)

  # Turn-to-Diarize: Whisper-SCD <st> + FlaxSpeaker-XL + CL-Spectral
  t4 = time.time()
  turns_t2d = t2d_diarizer(
      wav_path, num_speakers=n_spk, scd_events=scd_events or None
  )
  t_t2d = time.time() - t4
  ac_t2d = diarizers.assign_speakers(scd_words, turns_t2d)

  # Streaming: 0-lookahead causal FlaxSegment ONNX + online centroids
  t5 = time.time()
  turns_stream = stream_diarizer(wav_path, num_speakers=n_spk)
  t_stream = time.time() - t5
  ac_stream = _assign_from_diarizer(
      stream_diarizer, word_segments, turns_stream
  )

  profiles: Dict[str, dict] = {
      "best-quality": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_flax, t_flax, ref_12b
      ),
      "max": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_fusion, t_fusion, ref_12b
      ),
      "balanced": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_ecapa, t_ecapa, ref_12b
      ),
      "fast": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_ecapa, t_ecapa, ref_e4b
      ),
      "acoustic-only": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_ecapa, t_ecapa, None
      ),
      "hybrid-scd": _build_profile_entry(
          ex_id,
          scd_words,
          t_scd_asr,
          ac_hybrid,
          t_hybrid,
          ref_e4b,
          scd_events=scd_times,
      ),
      "turn-to-diarize": _build_profile_entry(
          ex_id,
          scd_words,
          t_scd_asr,
          ac_t2d,
          t_t2d,
          None,
          scd_events=scd_times,
      ),
      "streaming": _build_profile_entry(
          ex_id, word_segments, t_asr, ac_stream, t_stream, None
      ),
  }
  primary = profiles[default_profile]
  return {
      "id": ex_id,
      "title": title,
      "description": description,
      "audio_url": rel_wav_path,
      "default_profile": default_profile,
      "preset_name": preset_name,
      "num_speakers": num_speakers,
      "asr_model": asr_model_name,
      "word_count": len(word_segments),
      "timings": primary["timings"],
      "detected_speakers": primary["detected_speakers"],
      "relabeled_words": primary["relabeled_words"],
      "words": primary["words"],
      "before_llm_text": primary["before_llm_text"],
      "after_llm_text": primary["after_llm_text"],
      "after_raw_text": primary["after_raw_text"],
      "rttm_before": primary["rttm_before"],
      "srt_before": primary["srt_before"],
      "rttm_after": primary["rttm_after"],
      "srt_after": primary["srt_after"],
      "profiles": profiles,
  }


def main() -> None:
  base_dir = os.path.dirname(os.path.abspath(__file__))
  asr_model = "openai/whisper-base.en"
  asr_engine = diarizers.WhisperWordASR(
      model_name_or_path=asr_model, device="cpu"
  )
  scd_asr_engine = diarizers.WhisperSCDASR(
      model_name_or_path=diarizers.DEFAULT_WHISPER_SCD_MODEL, device="cpu"
  )
  ecapa_diarizer = diarizers.ECAPASpectralDiarizer(
      preset=diarizers.UNIVERSAL_AUTO_PRESET, device="cpu"
  )
  flax_diarizer = diarizers.ECAPASpectralDiarizer(
      preset=diarizers.FLAXSPEAKER_XL_DIAR_PRESET, device="cpu"
  )
  fusion_diarizer = diarizers.ECAPASpectralDiarizer(
      preset=diarizers.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET, device="cpu"
  )
  t2d_diarizer = diarizers.TurnToDiarizeDiarizer(
      preset=diarizers.TURN_TO_DIARIZE_PRESET, device="cpu"
  )
  stream_diarizer = diarizers.StreamingDiarizer(
      segmentation_model=diarizers.DEFAULT_FLAXSEGMENT_CAUSAL_MODEL,
      encoder_name=diarizers.FLAXSEGMENT_CAUSAL_PRESET.encoder_name,
      device="cpu",
  )
  ref_e4b = diarizers.DiarizationLMRefiner(
      model_path_or_repo=_resolve_model_source(diarizers.DEFAULT_LLM_MODEL_V2),
      backend="gguf",
      n_ctx=2048,
      n_threads=8,
      prompt_config=diarizers.PromptConfig(use_locality_gate=True),
  )
  ref_12b = diarizers.DiarizationLMRefiner(
      model_path_or_repo=_resolve_model_source(
          diarizers.DEFAULT_LLM_MODEL_12B
      ),
      backend="gguf",
      n_ctx=2048,
      n_threads=8,
      prompt_config=diarizers.PromptConfig(use_locality_gate=True),
  )

  examples = [
      process_example(
          ex_id="example_1_telephony",
          title=(
              "Example 1: 2-Speaker Project Call (Apache-2.0 FlaxSegment v2.0)"
          ),
          description=(
              "Two-speaker call evaluated across all 8 zero-token Apache-2.0 "
              "v2.0.0 profiles (FlaxSegment powerset, Hybrid-SCD <st> fusion, "
              "Turn-to-Diarize, 0-lookahead Streaming, and DiarizationLM)."
          ),
          rel_wav_path="examples/example_conversation.wav",
          default_profile="best-quality",
          preset_name="FlaxSpeaker-XL-Diar-Adapt Auto (powerset_ward)",
          num_speakers=2,
          asr_model_name=asr_model,
          asr_engine=asr_engine,
          scd_asr_engine=scd_asr_engine,
          ecapa_diarizer=ecapa_diarizer,
          flax_diarizer=flax_diarizer,
          fusion_diarizer=fusion_diarizer,
          t2d_diarizer=t2d_diarizer,
          stream_diarizer=stream_diarizer,
          ref_e4b=ref_e4b,
          ref_12b=ref_12b,
      ),
      process_example(
          ex_id="example_2_meeting_3spk",
          title=(
              "Example 2: 3-Speaker Engineering Sync (v2.0 All-Profiles)"
          ),
          description=(
              "Three-speaker engineering sync comparing zero-token "
              "FlaxSegment with FlaxSpeaker-XL-Diar-Adapt, Dual-Encoder "
              "Fusion, Whisper-SCD Hybrid-SCD, Turn-to-Diarize, and "
              "Causal Streaming."
          ),
          rel_wav_path="examples/example_2_meeting_3spk.wav",
          default_profile="max",
          preset_name="FlaxSpeaker-XL-Diar + ECAPA Fusion (powerset_ward)",
          num_speakers=3,
          asr_model_name=asr_model,
          asr_engine=asr_engine,
          scd_asr_engine=scd_asr_engine,
          ecapa_diarizer=ecapa_diarizer,
          flax_diarizer=flax_diarizer,
          fusion_diarizer=fusion_diarizer,
          t2d_diarizer=t2d_diarizer,
          stream_diarizer=stream_diarizer,
          ref_e4b=ref_e4b,
          ref_12b=ref_12b,
      ),
  ]
  out_json = os.path.join(base_dir, "examples", "metadata.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"examples": examples}, f, indent=2)
  print("Wrote", out_json)
  for ex in examples:
    print("===", ex["id"], "===")
    for p_name, p_val in ex["profiles"].items():
      rel = p_val["relabeled_words"]
      tot = p_val["timings"]["total_sec"]
      scd = len(p_val.get("scd_events", []))
      print(
          f"  [{p_name}] spks={p_val['detected_speakers']} "
          f"relabeled={rel}/{len(p_val['words'])} scd={scd} total={tot}s"
      )


if __name__ == "__main__":
  main()
