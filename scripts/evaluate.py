"""CLI script for evaluating WER, WDER, cpWER, SpkCntMAE, and RTTM DER/JER."""

import argparse
import json
import os

from diarizers import evaluation


def main() -> None:
  parser = argparse.ArgumentParser(
      description=(
          "Compute official Hungarian WER, WDER, cpWER, SpkCntMAE, or "
          "continuous-time RTTM DER and JER."
      )
  )
  parser.add_argument(
      "--input_json", default="", help="Decoded JSON path (WDER/cpWER)."
  )
  parser.add_argument(
      "--ref_rttm",
      "--ref-rttm",
      dest="ref_rttm",
      default="",
      help="Reference RTTM path for continuous-time DER/JER.",
  )
  parser.add_argument(
      "--hyp_rttm",
      "--hyp-rttm",
      dest="hyp_rttm",
      default="",
      help="Hypothesis RTTM path for continuous-time DER/JER.",
  )
  parser.add_argument(
      "--uem", default="", help="Optional UEM file for DER/JER scoring."
  )
  parser.add_argument(
      "--collar",
      type=float,
      default=0.0,
      help="Forgiveness collar per side in seconds (e.g. 0.25 for NIST).",
  )
  parser.add_argument(
      "--skip_overlap",
      "--skip-overlap",
      dest="skip_overlap",
      action="store_true",
      help="Exclude overlapping reference speech from DER/JER scoring.",
  )
  parser.add_argument("--output_json", default="", help="Report JSON path.")
  parser.add_argument("--ref_text_field", default="ref_text")
  parser.add_argument("--hyp_text_field", default="hyp_text")
  parser.add_argument("--ref_spk_field", default="ref_spk")
  parser.add_argument("--hyp_spk_field", default="hyp_spk_llm")
  parser.add_argument(
      "--compare_baseline",
      action="store_true",
      help="Also evaluate hyp_spk baseline and compute paired bootstrap CIs.",
  )
  parser.add_argument("--bootstrap_resamples", type=int, default=10000)
  args = parser.parse_args()

  if args.ref_rttm or args.hyp_rttm:
    if not (args.ref_rttm and args.hyp_rttm):
      raise ValueError("Provide both --ref_rttm and --hyp_rttm for DER/JER.")
    res = evaluation.evaluate_rttm_files(
        ref_rttm=args.ref_rttm,
        hyp_rttm=args.hyp_rttm,
        uem=args.uem or None,
        collar_each_side=args.collar,
        skip_overlap=args.skip_overlap,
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
        "Provide --input_json or both --ref_rttm and --hyp_rttm."
    )

  res_llm = evaluation.evaluate_json_file(
      args.input_json,
      ref_text_field=args.ref_text_field,
      hyp_text_field=args.hyp_text_field,
      ref_spk_field=args.ref_spk_field,
      hyp_spk_field=args.hyp_spk_field,
  )

  report = {
      "evaluated_field": args.hyp_spk_field,
      "metrics": {k: v for k, v in res_llm.items() if k != "utterances"},
  }

  if args.compare_baseline:
    res_base = evaluation.evaluate_json_file(
        args.input_json,
        ref_text_field=args.ref_text_field,
        hyp_text_field=args.hyp_text_field,
        ref_spk_field=args.ref_spk_field,
        hyp_spk_field="hyp_spk",
    )
    report["baseline_metrics"] = {
        k: v for k, v in res_base.items() if k != "utterances"
    }
    report["paired_bootstrap_ci"] = evaluation.bootstrap_paired_ci(
        res_llm["utterances"],
        res_base["utterances"],
        num_resamples=args.bootstrap_resamples,
    )
    report["paired_bootstrap_ci"]["comparison"] = (
        f"{args.hyp_spk_field} - hyp_spk"
    )

  print(json.dumps(report, indent=2))
  if args.output_json:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
    )
    with open(args.output_json, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)


if __name__ == "__main__":
  main()
