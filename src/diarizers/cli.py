"""Command-line interface for the unified Diarizers package."""

import argparse
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import sys
from typing import Any, Dict, List, Optional

from diarizers import adapters
from diarizers import configs
from diarizers import dataprep
from diarizers import evaluation
from diarizers import export
from diarizers import flaxsegment_backend
from diarizers import llm
from diarizers import pipeline
from diarizers import train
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


def _probe_module(mod_name: str, dist_name: Optional[str] = None) -> Dict[
    str, Any
]:
  """Probes whether a Python module is installed and retrieves its version."""
  try:
    spec = importlib.util.find_spec(mod_name)
  except (ModuleNotFoundError, ValueError):
    spec = None
  if spec is None:
    return {"installed": False, "version": None}
  ver: Optional[str] = None
  for cand in (dist_name or mod_name, mod_name.replace("_", "-")):
    try:
      ver = importlib.metadata.version(cand)
      break
    except Exception:
      continue
  return {"installed": True, "version": ver}


def run_doctor() -> Dict[str, Any]:
  """Collects environment, acceleration, and zero-token Apache-2.0 checks."""
  import diarizers

  core_specs = [
      ("numpy", "numpy"),
      ("scipy", "scipy"),
      ("torch", "torch"),
      ("safetensors", "safetensors"),
      ("transformers", "transformers"),
      ("huggingface_hub", "huggingface-hub"),
      ("soundfile", "soundfile"),
  ]
  optional_specs = [
      ("onnxruntime", "onnxruntime"),
      ("faster_whisper", "faster-whisper"),
      ("qwen_asr", "qwen-asr"),
      ("llama_cpp", "llama-cpp-python"),
      ("av", "av"),
      ("sklearn", "scikit-learn"),
      ("bitsandbytes", "bitsandbytes"),
      ("pyannote.core", "pyannote.core"),
  ]

  core_pkgs = {m: _probe_module(m, d) for m, d in core_specs}
  opt_pkgs = {m: _probe_module(m, d) for m, d in optional_specs}

  cuda_avail = False
  cuda_devices: List[str] = []
  mps_avail = False
  if core_pkgs["torch"]["installed"]:
    try:
      import torch

      cuda_avail = bool(torch.cuda.is_available())
      if cuda_avail:
        cuda_devices = [
            torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        ]
      mps_mod = getattr(torch.backends, "mps", None)
      mps_avail = bool(mps_mod is not None and mps_mod.is_available())
    except Exception:
      pass

  ort_providers: List[str] = []
  if opt_pkgs["onnxruntime"]["installed"]:
    try:
      import onnxruntime as ort

      ort_providers = list(ort.get_available_providers())
    except Exception:
      pass

  ffmpeg_path = shutil.which("ffmpeg")
  audiocpp_path = os.environ.get("DIARIZERS_AUDIOCPP_CLI") or shutil.which(
      "audiocpp_cli"
  )
  default_seg = configs.DEFAULT_SEGMENTATION_MODEL
  is_apache_default = flaxsegment_backend.is_flaxsegment_model_id(default_seg)
  hf_token_set = bool(
      os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  )
  model_dir = os.environ.get("DIARIZERS_MODEL_DIR", "/tmp/diarizers_models")

  core_ready = all(
      core_pkgs[m]["installed"] for m in ("numpy", "scipy", "safetensors")
  ) and (
      core_pkgs["torch"]["installed"] or opt_pkgs["onnxruntime"]["installed"]
  )
  recommendations: List[str] = []
  if not opt_pkgs["onnxruntime"]["installed"]:
    recommendations.append(
        'Install ONNX acceleration for FlaxSegment: `pip install '
        '"diarizers[onnx]"`'
    )
  if not opt_pkgs["faster_whisper"]["installed"]:
    recommendations.append(
        'Install 4-8x faster Whisper ASR: `pip install "diarizers[fast-asr]"`'
    )
  if not opt_pkgs["llama_cpp"]["installed"]:
    recommendations.append(
        'Install CPU/GPU GGUF DiarizationLM: `pip install "diarizers[llm]"`'
    )
  if not ffmpeg_path and not opt_pkgs["av"]["installed"]:
    recommendations.append(
        "Install `ffmpeg` or `pip install av` for MP3/M4A/MP4/WEBM decoding"
    )

  return {
      "diarizers_version": diarizers.__version__,
      "python_version": platform.python_version(),
      "platform": platform.platform(),
      "cpu_count": os.cpu_count() or 1,
      "default_segmentation_model": default_seg,
      "apache2_zero_token_ready": bool(is_apache_default and core_ready),
      "zero_token_default_segmentation": is_apache_default,
      "hf_token_configured": hf_token_set,
      "model_cache_dir": model_dir,
      "acceleration": {
          "cuda_available": cuda_avail,
          "cuda_devices": cuda_devices,
          "mps_available": mps_avail,
          "onnxruntime_providers": ort_providers,
      },
      "binaries": {
          "ffmpeg": ffmpeg_path,
          "audiocpp_cli": audiocpp_path,
      },
      "core_packages": core_pkgs,
      "optional_packages": opt_pkgs,
      "recommendations": recommendations,
  }


def _cmd_doctor(args: argparse.Namespace) -> None:
  """Prints actionable environment and Apache-2.0 zero-token diagnostics."""
  report = run_doctor()
  if getattr(args, "json_output", False):
    print(json.dumps(report, indent=2))
    return

  print(
      f"Diarizers v{report['diarizers_version']} Doctor "
      f"(Python {report['python_version']} | {report['cpu_count']} CPUs)"
  )
  seg_status = (
      "OK (100% Apache-2.0, zero HF token required)"
      if report["apache2_zero_token_ready"]
      else "INCOMPLETE (install torch or onnxruntime)"
  )
  print(
      f"  Zero-token Apache-2.0 default: {seg_status}\n"
      f"  Default segmentation model:    "
      f"{report['default_segmentation_model']}"
  )
  acc = report["acceleration"]
  gpu_str = (
      ", ".join(acc["cuda_devices"])
      if acc["cuda_available"]
      else ("Apple MPS" if acc["mps_available"] else "CPU only")
  )
  ort_str = (
      ", ".join(acc["onnxruntime_providers"])
      if acc["onnxruntime_providers"]
      else "not installed"
  )
  print(f"  Compute acceleration:          {gpu_str}")
  print(f"  ONNX Runtime providers:        {ort_str}")
  print(
      f"  Media decoders (ffmpeg/av):    "
      f"ffmpeg={'OK' if report['binaries']['ffmpeg'] else 'missing'}, "
      f"av={'OK' if report['optional_packages']['av']['installed'] else 'no'}"
  )
  print("  Core backends:")
  for name, info in report["core_packages"].items():
    mark = f"OK ({info['version'] or 'installed'})" if info["installed"] else (
        "MISSING"
    )
    print(f"    - {name}: {mark}")
  print("  Optional backends:")
  for name, info in report["optional_packages"].items():
    mark = f"OK ({info['version'] or 'installed'})" if info["installed"] else (
        "not installed"
    )
    print(f"    - {name}: {mark}")
  if report["recommendations"]:
    print("  Recommendations:")
    for rec in report["recommendations"]:
      print(f"    * {rec}")


def _cmd_prepare_data(args: argparse.Namespace) -> None:
  if args.generate_synthetic:
    raw_data = dataprep.generate_synthetic_dataset(
        num_utterances=args.num_synthetic, seed=args.seed
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
    )
    with open(args.output_json, "w", encoding="utf-8") as f:
      json.dump(raw_data, f, indent=2, ensure_ascii=False)
    print(f"Generated synthetic dataset at {args.output_json}")
    return

  if not args.input_json:
    raise ValueError("Provide --input_json or --generate_synthetic.")
  with open(args.input_json, "r", encoding="utf-8") as f:
    data = json.load(f)
  sft_rows = dataprep.build_sft_dataset(
      data.get("utterances", []),
      include_deg2ref=args.flavor in ("both", "deg2ref"),
      use_locality_oracle=not args.no_locality_oracle,
      max_chunk_chars=args.max_chunk_chars,
      flavor=args.flavor,
  )
  os.makedirs(
      os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
  )
  with open(args.output_json, "w", encoding="utf-8") as f:
    json.dump(sft_rows, f, indent=2, ensure_ascii=False)
  print(f"Wrote {len(sft_rows)} SFT examples to {args.output_json}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
  ref_rttm = getattr(args, "ref_rttm", "")
  hyp_rttm = getattr(args, "hyp_rttm", "")
  if ref_rttm or hyp_rttm:
    if not (ref_rttm and hyp_rttm):
      raise ValueError("Provide both --ref_rttm and --hyp_rttm for DER/JER.")
    res = evaluation.evaluate_rttm_files(
        ref_rttm=ref_rttm,
        hyp_rttm=hyp_rttm,
        uem=getattr(args, "uem", None) or None,
        collar_each_side=float(getattr(args, "collar", 0.0)),
        skip_overlap=bool(getattr(args, "skip_overlap", False)),
    )
    summary = {k: v for k, v in res.items() if k != "recordings"}
    print(json.dumps(summary, indent=2))
    if args.output_json:
      os.makedirs(
          os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
      )
      with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return

  if not args.input_json:
    raise ValueError(
        "Provide --input_json (WDER/cpWER) or both --ref_rttm and --hyp_rttm "
        "(DER/JER)."
    )
  with open(args.input_json, "r", encoding="utf-8") as f:
    data = json.load(f)
  utts = data.get("utterances", [])
  res: dict = {"utterances": []}
  if utts and args.hyp_spk_field not in utts[0] and "hyp_spk" in utts[0]:
    hyp_spk_field = "hyp_spk"
  else:
    hyp_spk_field = args.hyp_spk_field
  res = evaluation.evaluate_json_dict(
      data,
      ref_text_field=args.ref_text_field,
      hyp_text_field=args.hyp_text_field,
      ref_spk_field=args.ref_spk_field,
      hyp_spk_field=hyp_spk_field,
  )
  summary = {k: v for k, v in res.items() if k != "utterances"}
  if args.bootstrap_samples > 0 and utts:
    base_eval = evaluation.evaluate_json_dict(
        data,
        ref_text_field=args.ref_text_field,
        hyp_text_field=args.hyp_text_field,
        ref_spk_field=args.ref_spk_field,
        hyp_spk_field="hyp_spk",
    )
    summary["bootstrap_ci"] = evaluation.bootstrap_paired_ci(
        res["utterances"],
        base_eval["utterances"],
        num_resamples=args.bootstrap_samples,
    )
    summary["bootstrap_ci"]["comparison"] = f"{hyp_spk_field} - hyp_spk"
  print(json.dumps(summary, indent=2))
  if args.output_json:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
    )
    with open(args.output_json, "w", encoding="utf-8") as f:
      json.dump(res, f, indent=2)


def _resolve_cli_llm_model(
    llm_arg: Optional[str],
    profile_arg: Optional[str],
    for_audio: bool,
) -> Optional[str]:
  """Resolves CLI --llm-model and --profile with 'none' support."""
  if llm_arg is not None:
    if llm_arg.strip().lower() in ("", "none", "off", "false"):
      return None
    return llm_arg
  if profile_arg is not None or for_audio:
    prof = configs.resolve_pipeline_profile(profile_arg or "best-quality")
    return prof.llm_model_or_path
  return None


def _cmd_infer(args: argparse.Namespace) -> None:
  use_lg = not getattr(args, "no_locality_gate", False)
  profile_arg = getattr(args, "profile", None)
  if args.input_json:
    with open(args.input_json, "r", encoding="utf-8") as f:
      data = json.load(f)
    llm_model = _resolve_cli_llm_model(
        args.llm_model, profile_arg, for_audio=False
    )
    refiner = llm.DiarizationLMRefiner(
        model_path_or_repo=llm_model,
        gguf_filename=args.gguf_file,
        backend=args.llm_backend,
        prompt_config=configs.PromptConfig(use_locality_gate=use_lg),
        device=args.device,
        quantization=getattr(args, "llm_quantization", None),
        n_gpu_layers=getattr(args, "llm_gpu_layers", None),
    )
    refined = refiner.refine_json_dict(data)
    if args.output_json:
      os.makedirs(
          os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
      )
      with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(refined, f, indent=2, ensure_ascii=False)
    print(f"Refined {len(refined.get('utterances', []))} utterances.")
    return

  if not args.audio:
    raise ValueError("Provide --audio or --input_json.")
  prof = configs.resolve_pipeline_profile(profile_arg or "best-quality")
  if args.preset:
    preset = _PRESET_MAP.get(args.preset.lower(), prof.diarization)
  else:
    preset = prof.diarization
  encoder_override = getattr(args, "encoder_model", None)
  mode_override = getattr(args, "diarization_mode", None)
  if encoder_override:
    preset = configs.adapt_preset_for_encoder(
        preset, encoder_override, diarization_mode=mode_override
    )
  elif mode_override:
    preset = dataclasses.replace(preset, diarization_mode=mode_override)
  llm_model = _resolve_cli_llm_model(
      args.llm_model, profile_arg, for_audio=True
  )
  raw_lang = getattr(args, "language", None)
  eff_lang = (
      None
      if raw_lang is None or str(raw_lang).strip().lower() in ("", "auto")
      else str(raw_lang)
  )
  pipe_kwargs = {
      "asr_model": args.asr_model or prof.asr_model,
      "asr_backend": getattr(args, "asr_backend", "auto"),
      "diarizer_preset": preset,
      "segmentation_model": args.segmentation_model,
      "llm_model_or_path": llm_model,
      "llm_gguf_filename": args.gguf_file,
      "llm_backend": args.llm_backend,
      "llm_quantization": getattr(args, "llm_quantization", None),
      "llm_n_gpu_layers": getattr(args, "llm_gpu_layers", None),
      "device": args.device,
      "use_locality_gate": use_lg,
      "profile": prof.name,
      "word_aligner_backend": getattr(args, "word_aligner_backend", "auto"),
      "language": eff_lang,
  }
  word_aligner_arg = getattr(args, "word_aligner", None)
  if word_aligner_arg is not None:
    pipe_kwargs["word_aligner"] = word_aligner_arg
  pipe = pipeline.DiarizersPipeline.from_pretrained(**pipe_kwargs)
  transcript = pipe(args.audio, num_speakers=args.num_speakers)
  keep_punct = not bool(getattr(args, "no_punctuation", False))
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
    rttm_mode = getattr(args, "rttm_mode", "auto")
    allow_overlap = not bool(getattr(args, "no_overlap", False))
    with open(args.output_rttm, "w", encoding="utf-8") as f:
      f.write(
          transcript.to_rttm(mode=rttm_mode, allow_overlap=allow_overlap)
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


def _cmd_refine(args: argparse.Namespace) -> None:
  """Refines WhisperX JSON or RTTM + transcript JSON with DiarizationLM."""
  use_lg = not bool(getattr(args, "no_locality_gate", False))
  llm_model = _resolve_cli_llm_model(
      args.llm_model, args.profile, for_audio=True
  )
  refiner = llm.DiarizationLMRefiner(
      model_path_or_repo=llm_model,
      gguf_filename=args.gguf_file,
      backend=args.llm_backend,
      prompt_config=configs.PromptConfig(use_locality_gate=use_lg),
      device=args.device,
      quantization=getattr(args, "llm_quantization", None),
      n_gpu_layers=getattr(args, "llm_gpu_layers", None),
  )

  if args.whisperx_json:
    with open(args.whisperx_json, "r", encoding="utf-8") as f:
      wx_data = json.load(f)
    refined_wx = adapters.refine_whisperx(
        wx_data,
        refiner=refiner,
        use_locality_gate=use_lg,
        speaker_prefix_style=args.speaker_style,
        split_segments_on_speaker_change=bool(args.split_segments),
    )
    if args.output_json:
      os.makedirs(
          os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
      )
      with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(refined_wx, f, indent=2, ensure_ascii=False)
    if args.output_rttm or args.output_srt or args.output_vtt:
      raw_rec_id = (
          args.recording_id
          or os.path.splitext(os.path.basename(args.whisperx_json))[0]
          or "whisperx"
      )
      rec_id = types._sanitize_rttm_token(raw_rec_id, "whisperx")
      keep_punct = not bool(getattr(args, "no_punctuation", False))
      wx_transcript = adapters.whisperx_to_diarized_transcript(
          refined_wx, utterance_id=rec_id
      )
      if args.output_rttm:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output_rttm)), exist_ok=True
        )
        with open(args.output_rttm, "w", encoding="utf-8") as f:
          f.write(wx_transcript.to_rttm(mode="words") + "\n")
      if args.output_srt:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output_srt)), exist_ok=True
        )
        with open(args.output_srt, "w", encoding="utf-8") as f:
          f.write(
              wx_transcript.to_srt(preserve_punctuation=keep_punct) + "\n"
          )
      if args.output_vtt:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output_vtt)), exist_ok=True
        )
        with open(args.output_vtt, "w", encoding="utf-8") as f:
          f.write(
              wx_transcript.to_vtt(preserve_punctuation=keep_punct) + "\n"
          )
    meta = refined_wx.get("diarizers_meta", {})
    print(
        f"Refined WhisperX JSON: {meta.get('relabeled_words', 0)}/"
        f"{meta.get('total_words', 0)} words relabeled."
    )
    return

  if args.rttm and args.transcript_json:
    with open(args.transcript_json, "r", encoding="utf-8") as f:
      tr_data = json.load(f)
    transcript = adapters.refine_rttm(
        args.rttm,
        tr_data,
        refiner=refiner,
        use_locality_gate=use_lg,
        recording_id=args.recording_id or None,
    )
    keep_punct = not bool(getattr(args, "no_punctuation", False))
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
        f.write(transcript.to_rttm(mode="words") + "\n")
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
    return

  raise ValueError(
      "Provide --whisperx-json OR both --rttm and --transcript-json."
  )


def _cmd_train(args: argparse.Namespace) -> None:
  records = train.prepare_sft_records_from_json(args.train_json)
  print(f"Loaded {len(records)} SFT training records from {args.train_json}")
  cfg = train.TrainingConfig(
      model_name_or_path=args.model_name_or_path,
      output_dir=args.output_dir,
      lora_rank=args.lora_rank,
      lora_alpha=args.lora_rank,
      learning_rate=args.learning_rate,
      batch_size=args.batch_size,
      max_steps=args.max_steps,
      use_unsloth=args.use_unsloth,
  )
  if args.dry_run:
    os.makedirs(args.output_dir, exist_ok=True)
    plan_path = os.path.join(args.output_dir, "training_plan_summary.json")
    with open(plan_path, "w", encoding="utf-8") as f:
      json.dump(
          {
              "num_records": len(records),
              "model_name_or_path": cfg.model_name_or_path,
              "lora_rank": cfg.lora_rank,
              "learning_rate": cfg.learning_rate,
              "max_steps": cfg.max_steps,
          },
          f,
          indent=2,
      )
    return
  res = train.run_lora_sft_training(records, cfg=cfg)
  print(json.dumps(res, indent=2))


def _cmd_export(args: argparse.Namespace) -> None:
  out_dir = export.export_merged_safetensors(
      adapter_or_model_dir=args.model_dir,
      output_dir=args.output_dir,
      base_model_name_or_path=args.base_model,
  )
  result: dict = {"safetensors_dir": out_dir}
  out_gguf = args.output_gguf
  if not out_gguf and getattr(args, "export_gguf", False):
    out_gguf = os.path.join(out_dir, "model-q4_k_m.gguf")
  if out_gguf:
    result["gguf"] = export.export_gguf_q4_k_m(
        hf_model_dir=out_dir,
        output_gguf_path=out_gguf,
        llama_cpp_dir=args.llama_cpp_dir,
        quant_type="Q4_K_M",
    )
  print(json.dumps(result, indent=2))


def main(argv: Optional[List[str]] = None) -> None:
  """Main CLI entrypoint for diarizers."""
  parser = argparse.ArgumentParser(
      prog="diarizers",
      description=(
          "Unified Open-Source ASR + Speaker Diarization + DiarizationLM"
      ),
  )
  sub = parser.add_subparsers(dest="command", required=True)

  for cmd_name in ("prepare-data", "prepare-sft-data"):
    p_prep = sub.add_parser(cmd_name, help="Prepare SFT dataset JSON")
    p_prep.add_argument(
        "--input_json",
        "--input-json",
        dest="input_json",
        default="",
        help="Input utterances JSON",
    )
    p_prep.add_argument(
        "--output_json",
        "--output-json",
        dest="output_json",
        required=True,
        help="Output SFT or synthetic JSON",
    )
    p_prep.add_argument(
        "--generate_synthetic",
        "--generate-synthetic",
        dest="generate_synthetic",
        action="store_true",
        help="Generate synthetic multi-speaker dataset",
    )
    p_prep.add_argument(
        "--num_synthetic",
        "--num-synthetic",
        dest="num_synthetic",
        type=int,
        default=8,
    )
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument(
        "--flavor",
        default="both",
        choices=["both", "hyp2ora", "deg2ref"],
        help="SFT training prompt flavor",
    )
    p_prep.add_argument(
        "--max_chunk_chars",
        "--max-chunk-chars",
        dest="max_chunk_chars",
        type=int,
        default=4000,
    )
    p_prep.add_argument(
        "--no_locality_oracle",
        "--no-locality-oracle",
        dest="no_locality_oracle",
        action="store_true",
    )
    p_prep.set_defaults(func=_cmd_prepare_data)

  p_eval = sub.add_parser(
      "evaluate", help="Compute WER, WDER, cpWER, MAE, or RTTM DER/JER"
  )
  p_eval.add_argument(
      "--input_json", "--input-json", dest="input_json", default=""
  )
  p_eval.add_argument(
      "--ref_rttm",
      "--ref-rttm",
      dest="ref_rttm",
      default="",
      help="Reference RTTM path for continuous-time DER/JER",
  )
  p_eval.add_argument(
      "--hyp_rttm",
      "--hyp-rttm",
      dest="hyp_rttm",
      default="",
      help="Hypothesis RTTM path for continuous-time DER/JER",
  )
  p_eval.add_argument(
      "--uem",
      default="",
      help="Optional UEM file restricting DER/JER evaluation regions",
  )
  p_eval.add_argument(
      "--collar",
      type=float,
      default=0.0,
      help="Forgiveness collar on each side in seconds (e.g. 0.25 for NIST)",
  )
  p_eval.add_argument(
      "--skip_overlap",
      "--skip-overlap",
      dest="skip_overlap",
      action="store_true",
      help="Exclude overlapping reference speech from DER/JER scoring",
  )
  p_eval.add_argument(
      "--output_json", "--output-json", dest="output_json", default=""
  )
  p_eval.add_argument(
      "--ref_text_field",
      "--ref-text-field",
      dest="ref_text_field",
      default="ref_text",
  )
  p_eval.add_argument(
      "--hyp_text_field",
      "--hyp-text-field",
      dest="hyp_text_field",
      default="hyp_text",
  )
  p_eval.add_argument(
      "--ref_spk_field",
      "--ref-spk-field",
      dest="ref_spk_field",
      default="ref_spk",
  )
  p_eval.add_argument(
      "--hyp_spk_field",
      "--hyp-spk-field",
      dest="hyp_spk_field",
      default="hyp_spk_llm",
  )
  p_eval.add_argument(
      "--bootstrap_samples",
      "--bootstrap-samples",
      dest="bootstrap_samples",
      type=int,
      default=0,
  )
  p_eval.set_defaults(func=_cmd_evaluate)

  for cmd_name in ("infer", "run"):
    p_inf = sub.add_parser(
        cmd_name, help="Run end-to-end diarization inference"
    )
    p_inf.add_argument("--audio", default="", help="Path to input WAV file")
    p_inf.add_argument(
        "--input_json",
        "--input-json",
        dest="input_json",
        default="",
        help="Path to input JSON",
    )
    p_inf.add_argument(
        "--output_json",
        "--output-json",
        dest="output_json",
        default="",
        help="Path to output JSON",
    )
    p_inf.add_argument(
        "--output_rttm",
        "--output-rttm",
        dest="output_rttm",
        default="",
        help="Path to output RTTM",
    )
    p_inf.add_argument(
        "--output_srt",
        "--output-srt",
        dest="output_srt",
        default="",
        help="Path to output SRT subtitles",
    )
    p_inf.add_argument(
        "--output_vtt",
        "--output-vtt",
        dest="output_vtt",
        default="",
        help="Path to output VTT subtitles",
    )
    p_inf.add_argument(
        "--profile",
        default=None,
        choices=sorted(configs.PIPELINE_PROFILE_ALIASES.keys()),
        help=(
            "High-level quality/speed profile: best-quality (default), "
            "max, balanced, fast, acoustic-only, hybrid-scd, "
            "turn-to-diarize, or streaming"
        ),
    )
    p_inf.add_argument(
        "--preset",
        default=None,
        choices=sorted(_PRESET_MAP.keys()),
        help="Optional acoustic diarization preset override",
    )
    p_inf.add_argument(
        "--encoder_model",
        "--encoder-model",
        dest="encoder_model",
        default=None,
        help="Optional speaker encoder HF repo/path override",
    )
    p_inf.add_argument(
        "--diarization_mode",
        "--diarization-mode",
        dest="diarization_mode",
        default=None,
        choices=[
            "powerset_ward",
            "sliding_spectral",
            "turn_to_diarize",
            "streaming",
        ],
        help="Acoustic clustering engine mode",
    )
    p_inf.add_argument(
        "--asr_model",
        "--asr-model",
        dest="asr_model",
        default="",
        help="Optional ASR model override (defaults to profile ASR model)",
    )
    p_inf.add_argument(
        "--asr_backend",
        "--asr-backend",
        dest="asr_backend",
        default="auto",
        choices=["auto", "transformers", "faster-whisper", "whisper-scd"],
        help="ASR backend engine (auto prefers faster-whisper or whisper-scd)",
    )
    p_inf.add_argument(
        "--word_aligner",
        "--word-aligner",
        dest="word_aligner",
        default=None,
        help=(
            "Word-level forced aligner override: 'qwen3', HF repo/GGUF path, "
            "or 'none' to disable (default: enabled for best-quality/max/"
            "balanced)"
        ),
    )
    p_inf.add_argument(
        "--word_aligner_backend",
        "--word-aligner-backend",
        dest="word_aligner_backend",
        default="auto",
        choices=["auto", "audiocpp", "transformers"],
        help="Runtime backend for Qwen3-ForcedAligner",
    )
    p_inf.add_argument(
        "--language",
        default="auto",
        help=(
            "Spoken language code for ASR and forced alignment "
            "(default: auto-detect; e.g. en, zh, ja, es)"
        ),
    )
    p_inf.add_argument(
        "--no_punctuation",
        "--no-punctuation",
        dest="no_punctuation",
        action="store_true",
        help="Emit lowercase normalized transcript without punctuation",
    )
    p_inf.add_argument(
        "--rttm_mode",
        "--rttm-mode",
        dest="rttm_mode",
        default="auto",
        choices=["auto", "hybrid", "acoustic", "words"],
        help="RTTM generation mode (default: auto -> hybrid when available)",
    )
    p_inf.add_argument(
        "--no_overlap",
        "--no-overlap",
        dest="no_overlap",
        action="store_true",
        help="Emit single-speaker non-overlapping RTTM segments",
    )
    p_inf.add_argument(
        "--segmentation_model",
        "--segmentation-model",
        dest="segmentation_model",
        default="default",
        help=(
            "Segmentation model ID/path ('default' uses Apache-2.0 "
            "FlaxSegment; 'pyannote/segmentation-3.0' for legacy baseline)"
        ),
    )
    p_inf.add_argument(
        "--llm_model", "--llm-model", dest="llm_model", default=None
    )
    p_inf.add_argument(
        "--gguf_file",
        "--gguf-file",
        dest="gguf_file",
        default=None,
        help="GGUF filename in Hugging Face repo",
    )
    p_inf.add_argument(
        "--llm_backend",
        "--llm-backend",
        dest="llm_backend",
        default="auto",
        choices=["auto", "gguf", "transformers"],
        help="LLM inference backend",
    )
    p_inf.add_argument(
        "--llm_quantization",
        "--llm-quantization",
        dest="llm_quantization",
        default=None,
        choices=["4bit", "8bit"],
        help="Optional HF bitsandbytes quantization on GPU (4bit or 8bit)",
    )
    p_inf.add_argument(
        "--llm_gpu_layers",
        "--llm-gpu-layers",
        dest="llm_gpu_layers",
        type=int,
        default=None,
        help="Optional llama.cpp GPU layer offload (-1 = all layers on GPU)",
    )
    p_inf.add_argument(
        "--num_speakers",
        "--num-speakers",
        dest="num_speakers",
        type=int,
        default=None,
    )
    p_inf.add_argument(
        "--no_locality_gate",
        "--no-locality-gate",
        dest="no_locality_gate",
        action="store_true",
        help="Disable LG-TPST locality gate and use Raw-TPST",
    )
    p_inf.add_argument("--device", default="cpu")
    p_inf.set_defaults(func=_cmd_infer)

  p_ref = sub.add_parser(
      "refine",
      help="Refine WhisperX JSON or RTTM + transcript JSON with DiarizationLM",
  )
  p_ref.add_argument(
      "--whisperx_json",
      "--whisperx-json",
      dest="whisperx_json",
      default="",
      help="Input WhisperX output JSON file",
  )
  p_ref.add_argument(
      "--rttm",
      default="",
      help="Input RTTM file (pair with --transcript-json)",
  )
  p_ref.add_argument(
      "--transcript_json",
      "--transcript-json",
      dest="transcript_json",
      default="",
      help="Input transcript/words JSON (WhisperX, word list, or turn list)",
  )
  p_ref.add_argument(
      "--recording_id",
      "--recording-id",
      dest="recording_id",
      default="",
      help="Optional recording ID inside a multi-recording RTTM",
  )
  p_ref.add_argument(
      "--output_json", "--output-json", dest="output_json", default=""
  )
  p_ref.add_argument(
      "--output_rttm", "--output-rttm", dest="output_rttm", default=""
  )
  p_ref.add_argument(
      "--output_srt", "--output-srt", dest="output_srt", default=""
  )
  p_ref.add_argument(
      "--output_vtt", "--output-vtt", dest="output_vtt", default=""
  )
  p_ref.add_argument(
      "--profile",
      default="best-quality",
      choices=sorted(configs.PIPELINE_PROFILE_ALIASES.keys()),
      help="Pipeline profile supplying default DiarizationLM checkpoint",
  )
  p_ref.add_argument(
      "--llm_model", "--llm-model", dest="llm_model", default=None
  )
  p_ref.add_argument(
      "--gguf_file", "--gguf-file", dest="gguf_file", default=None
  )
  p_ref.add_argument(
      "--llm_backend",
      "--llm-backend",
      dest="llm_backend",
      default="auto",
      choices=["auto", "gguf", "transformers"],
  )
  p_ref.add_argument(
      "--llm_quantization",
      "--llm-quantization",
      dest="llm_quantization",
      default=None,
      choices=["4bit", "8bit"],
  )
  p_ref.add_argument(
      "--llm_gpu_layers",
      "--llm-gpu-layers",
      dest="llm_gpu_layers",
      type=int,
      default=None,
  )
  p_ref.add_argument(
      "--speaker_style",
      "--speaker-style",
      dest="speaker_style",
      default="preserve",
      choices=["preserve", "numeric"],
      help="Speaker label format for refined WhisperX JSON",
  )
  p_ref.add_argument(
      "--split_segments",
      "--split-segments",
      dest="split_segments",
      action="store_true",
      help="Split WhisperX segments when refined speaker changes mid-segment",
  )
  p_ref.add_argument(
      "--no_locality_gate",
      "--no-locality-gate",
      dest="no_locality_gate",
      action="store_true",
  )
  p_ref.add_argument(
      "--no_punctuation",
      "--no-punctuation",
      dest="no_punctuation",
      action="store_true",
      help="Emit lowercase normalized transcript without punctuation",
  )
  p_ref.add_argument("--device", default="cpu")
  p_ref.set_defaults(func=_cmd_refine)

  p_train = sub.add_parser("train", help="Fine-tune DiarizationLM with LoRA")
  p_train.add_argument(
      "--train_json", "--train-json", dest="train_json", required=True
  )
  p_train.add_argument(
      "--model_name_or_path",
      "--model-name-or-path",
      dest="model_name_or_path",
      default="google/gemma-4-E4B",
  )
  p_train.add_argument(
      "--output_dir",
      "--output-dir",
      dest="output_dir",
      default="./checkpoints/diarizationlm_lora",
  )
  p_train.add_argument(
      "--lora_rank", "--lora-rank", dest="lora_rank", type=int, default=256
  )
  p_train.add_argument(
      "--learning_rate",
      "--learning-rate",
      dest="learning_rate",
      type=float,
      default=1.5e-4,
  )
  p_train.add_argument(
      "--batch_size", "--batch-size", dest="batch_size", type=int, default=4
  )
  p_train.add_argument(
      "--max_steps", "--max-steps", dest="max_steps", type=int, default=10000
  )
  p_train.add_argument(
      "--use_unsloth",
      "--use-unsloth",
      dest="use_unsloth",
      action="store_true",
  )
  p_train.add_argument(
      "--dry_run", "--dry-run", dest="dry_run", action="store_true"
  )
  p_train.set_defaults(func=_cmd_train)

  p_exp = sub.add_parser(
      "export", help="Merge LoRA Safetensors and quantize Q4_K_M GGUF"
  )
  p_exp.add_argument(
      "--model_dir",
      "--model-dir",
      "--model_path",
      "--model-path",
      dest="model_dir",
      required=True,
  )
  p_exp.add_argument(
      "--output_dir", "--output-dir", dest="output_dir", required=True
  )
  p_exp.add_argument(
      "--base_model", "--base-model", dest="base_model", default=None
  )
  p_exp.add_argument(
      "--output_gguf", "--output-gguf", dest="output_gguf", default=""
  )
  p_exp.add_argument(
      "--export_gguf",
      "--export-gguf",
      dest="export_gguf",
      action="store_true",
  )
  p_exp.add_argument(
      "--llama_cpp_dir",
      "--llama-cpp-dir",
      dest="llama_cpp_dir",
      default="./llama.cpp",
  )
  p_exp.set_defaults(func=_cmd_export)

  p_doc = sub.add_parser(
      "doctor",
      help="Check backends, hardware acceleration, and Apache-2.0 readiness",
  )
  p_doc.add_argument(
      "--json",
      dest="json_output",
      action="store_true",
      help="Output diagnostic report as JSON",
  )
  p_doc.set_defaults(func=_cmd_doctor)

  parsed = parser.parse_args(argv if argv is not None else sys.argv[1:])
  parsed.func(parsed)


if __name__ == "__main__":
  main()
