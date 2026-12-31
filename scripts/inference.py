"""CLI script for end-to-end Diarizers inference on WAV or JSON files."""

import argparse
import dataclasses
import json
import os

from diarizers import configs
from diarizers import llm
from diarizers import pipeline
from diarizers import types


_PRESET_MAP = {
    "telephony": configs.FISHER_TELEPHONY_PRESET,
    "fisher": configs.FISHER_TELEPHONY_PRESET,
    "callhome": configs.CALLHOME_TELEPHONY_PRESET,
    "ami": configs.AMI_MEETING_PRESET,
    "meeting": configs.MEETING_MULTISPK_PRESET,
    "auto": configs.UNIVERSAL_AUTO_PRESET,
    "universal": configs.UNIVERSAL_AUTO_PRESET,
    "flaxspeaker": configs.FLAXSPEAKER_XL_DIAR_PRESET,
    "flaxspeaker-diar": configs.FLAXSPEAKER_XL_DIAR_PRESET,
    "flaxspeaker-xl-diar": configs.FLAXSPEAKER_XL_DIAR_PRESET,
    "flaxspeaker-v2-diar": configs.FLAXSPEAKER_V2_DIAR_PRESET,
    "flaxspeaker-ecapa-fusion": configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET,
    "fusion": configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET,
    "flaxspeaker-large": configs.FLAXSPEAKER_LARGE_PRESET,
    "flaxspeaker-v2": configs.FLAXSPEAKER_V2_PRESET,
    "flaxspeaker-xl": configs.FLAXSPEAKER_XL_PRESET,
    "turn-to-diarize": configs.TURN_TO_DIARIZE_PRESET,
    "streaming": configs.FLAXSEGMENT_CAUSAL_PRESET,
}


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Run end-to-end Diarizers inference on audio or JSON."
  )
  parser.add_argument("--audio", default="", help="Path to input WAV file.")
  parser.add_argument(
      "--input_json", default="", help="Path to input JSON dataset."
  )
  parser.add_argument(
      "--output_json", default="", help="Path to save output JSON."
  )
  parser.add_argument("--output_rttm", default="", help="Optional RTTM path.")
  parser.add_argument("--output_srt", default="", help="Optional SRT path.")
  parser.add_argument("--output_vtt", default="", help="Optional VTT path.")
  parser.add_argument(
      "--profile",
      default=None,
      choices=sorted(configs.PIPELINE_PROFILE_ALIASES.keys()),
      help=(
          "High-level quality/speed profile: best-quality (default), "
          "max (dual-encoder fusion), balanced (ECAPA + 12B-v1), "
          "fast (E4B-v2), or acoustic-only."
      ),
  )
  parser.add_argument(
      "--preset",
      default=None,
      choices=sorted(_PRESET_MAP.keys()),
      help="Optional acoustic diarization preset override.",
  )
  parser.add_argument(
      "--encoder_model",
      default=None,
      help="Optional speaker encoder HF repo ID or local path override.",
  )
  parser.add_argument(
      "--diarization_mode",
      default=None,
      choices=[
          "powerset_ward",
          "sliding_spectral",
          "turn_to_diarize",
          "streaming",
      ],
      help="Acoustic clustering engine mode.",
  )
  parser.add_argument(
      "--asr_model",
      default="",
      help="Open-source Whisper/Whisper-SCD model ID or path.",
  )
  parser.add_argument(
      "--asr_backend",
      "--asr-backend",
      dest="asr_backend",
      default="auto",
      choices=["auto", "transformers", "faster-whisper", "whisper-scd"],
      help=(
          "ASR engine ('auto', 'transformers', 'faster-whisper', "
          "or 'whisper-scd')."
      ),
  )
  parser.add_argument(
      "--word_aligner",
      "--word-aligner",
      dest="word_aligner",
      default=None,
      help=(
          "Word-level forced aligner override ('qwen3', repo/GGUF path, or "
          "'none'; default inherits profile)."
      ),
  )
  parser.add_argument(
      "--word_aligner_backend",
      "--word-aligner-backend",
      dest="word_aligner_backend",
      default="auto",
      choices=["auto", "audiocpp", "transformers"],
      help="Runtime backend for Qwen3-ForcedAligner.",
  )
  parser.add_argument(
      "--language",
      default="auto",
      help="Spoken language code for ASR and forced alignment (default: auto).",
  )
  parser.add_argument(
      "--no_punctuation",
      "--no-punctuation",
      dest="no_punctuation",
      action="store_true",
      help="Emit lowercase normalized transcript without punctuation.",
  )
  parser.add_argument(
      "--rttm_mode",
      "--rttm-mode",
      dest="rttm_mode",
      default="auto",
      choices=["auto", "hybrid", "acoustic", "words"],
      help="RTTM generation mode (auto -> hybrid when available).",
  )
  parser.add_argument(
      "--no_overlap",
      "--no-overlap",
      dest="no_overlap",
      action="store_true",
      help="Emit single-speaker non-overlapping RTTM segments.",
  )
  parser.add_argument(
      "--segmentation_model",
      default="default",
      help=(
          "Neural speaker segmentation model ID or path "
          "('default' uses Apache-2.0 FlaxSegment; 'none' for sliding-window)."
      ),
  )
  parser.add_argument(
      "--llm_model",
      default=None,
      help="Optional DiarizationLM GGUF or HF model path/repo.",
  )
  parser.add_argument(
      "--gguf_file",
      default=None,
      help="Optional GGUF filename in Hugging Face repo.",
  )
  parser.add_argument(
      "--llm_backend",
      default="auto",
      choices=["auto", "gguf", "transformers"],
      help="LLM inference backend.",
  )
  parser.add_argument(
      "--llm_quantization",
      "--llm-quantization",
      dest="llm_quantization",
      default=None,
      choices=["4bit", "8bit"],
      help="Optional HF bitsandbytes quantization on GPU (4bit or 8bit).",
  )
  parser.add_argument(
      "--llm_gpu_layers",
      "--llm-gpu-layers",
      dest="llm_gpu_layers",
      type=int,
      default=None,
      help="Optional llama.cpp GPU offload layer count (-1 for all layers).",
  )
  parser.add_argument("--num_speakers", type=int, default=None)
  parser.add_argument(
      "--no_locality_gate",
      "--no-locality-gate",
      dest="no_locality_gate",
      action="store_true",
      help="Disable LG-TPST locality gate and use Raw-TPST.",
  )
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()

  use_lg = not args.no_locality_gate
  if args.input_json:
    with open(args.input_json, "r", encoding="utf-8") as f:
      data = json.load(f)
    if args.llm_model is not None:
      llm_model = (
          None
          if args.llm_model.strip().lower() in ("", "none", "off", "false")
          else args.llm_model
      )
    elif args.profile is not None:
      llm_model = configs.resolve_pipeline_profile(
          args.profile
      ).llm_model_or_path
    else:
      llm_model = None
    refiner = llm.DiarizationLMRefiner(
        model_path_or_repo=llm_model,
        gguf_filename=args.gguf_file,
        backend=args.llm_backend,
        prompt_config=configs.PromptConfig(use_locality_gate=use_lg),
        device=args.device,
        quantization=args.llm_quantization,
        n_gpu_layers=args.llm_gpu_layers,
    )
    out_data = refiner.refine_json_dict(data)
    if args.output_json:
      os.makedirs(
          os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
      )
      with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    print(f"Processed {len(out_data.get('utterances', []))} utterances.")
    return

  if not args.audio:
    raise ValueError("Provide --audio or --input_json.")
  prof = configs.resolve_pipeline_profile(args.profile or "best-quality")
  if args.preset:
    preset = _PRESET_MAP.get(args.preset.lower(), prof.diarization)
  else:
    preset = prof.diarization
  if args.encoder_model:
    preset = configs.adapt_preset_for_encoder(
        preset, args.encoder_model, diarization_mode=args.diarization_mode
    )
  elif args.diarization_mode:
    preset = dataclasses.replace(preset, diarization_mode=args.diarization_mode)
  if args.llm_model is not None:
    llm_model = (
        None
        if args.llm_model.strip().lower() in ("", "none", "off", "false")
        else args.llm_model
    )
  else:
    llm_model = prof.llm_model_or_path
  eff_lang = (
      None
      if not args.language or str(args.language).strip().lower() == "auto"
      else str(args.language)
  )
  pipe_kwargs = {
      "asr_model": args.asr_model or prof.asr_model,
      "asr_backend": args.asr_backend,
      "diarizer_preset": preset,
      "segmentation_model": args.segmentation_model,
      "llm_model_or_path": llm_model,
      "llm_gguf_filename": args.gguf_file,
      "llm_backend": args.llm_backend,
      "llm_quantization": args.llm_quantization,
      "llm_n_gpu_layers": args.llm_gpu_layers,
      "device": args.device,
      "use_locality_gate": use_lg,
      "profile": prof.name,
      "word_aligner_backend": args.word_aligner_backend,
      "language": eff_lang,
  }
  if args.word_aligner is not None:
    pipe_kwargs["word_aligner"] = args.word_aligner
  pipe = pipeline.DiarizersPipeline.from_pretrained(**pipe_kwargs)
  utt_id = types._sanitize_rttm_token(
      os.path.splitext(os.path.basename(args.audio))[0], "audio"
  )
  transcript = pipe(
      args.audio, utterance_id=utt_id, num_speakers=args.num_speakers
  )
  keep_punct = not args.no_punctuation
  print(
      transcript.to_text(
          use_llm_speaker=True, preserve_punctuation=keep_punct
      )
  )

  if args.output_json:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
    )
    with open(args.output_json, "w", encoding="utf-8") as f:
      f.write(transcript.to_json())
  if args.output_rttm:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_rttm)), exist_ok=True
    )
    with open(args.output_rttm, "w", encoding="utf-8") as f:
      f.write(
          transcript.to_rttm(
              mode=args.rttm_mode,
              allow_overlap=not args.no_overlap,
          )
          + "\n"
      )
  if args.output_srt:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_srt)), exist_ok=True
    )
    with open(args.output_srt, "w", encoding="utf-8") as f:
      f.write(transcript.to_srt(preserve_punctuation=keep_punct) + "\n")
  if args.output_vtt:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_vtt)), exist_ok=True
    )
    with open(args.output_vtt, "w", encoding="utf-8") as f:
      f.write(transcript.to_vtt(preserve_punctuation=keep_punct) + "\n")


if __name__ == "__main__":
  main()
