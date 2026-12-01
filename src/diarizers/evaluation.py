"""Hungarian WER, WDER, cpWER, SpkCntMAE, continuous-time DER/JER, and CIs."""

from collections.abc import Sequence
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import optimize

from diarizers import alignment

_EPS = 1e-9


def evaluate_utterance(
    ref_text: str,
    hyp_text: str,
    ref_spk: str,
    hyp_spk: str,
) -> Dict[str, Any]:
  """Computes exact Hungarian WER, WDER, cpWER, and SpkCntMAE."""
  ref_norm = alignment.normalize_text(ref_text)
  hyp_norm = alignment.normalize_text(hyp_text)
  ref_words = ref_norm.split()
  hyp_words = hyp_norm.split()
  ref_spks = [int(x) for x in alignment.speakers_transform(ref_spk.split())]
  hyp_spks = [int(x) for x in alignment.speakers_transform(hyp_spk.split())]

  if ref_words and len(ref_words) != len(ref_spks):
    raise ValueError(
        f"ref_text ({len(ref_words)} words) and ref_spk ({len(ref_spks)} "
        "labels) must have the same length."
    )
  if hyp_words and len(hyp_words) != len(hyp_spks):
    raise ValueError(
        f"hyp_text ({len(hyp_words)} words) and hyp_spk ({len(hyp_spks)} "
        "labels) must have the same length."
    )

  # 1. WER and WDER via Levenshtein word alignment + Hungarian matching
  wer_dist, align = alignment.levenshtein_with_edits(ref_norm, hyp_norm)
  wer_den = len(ref_words)
  wer_num = int(wer_dist)

  aligned_pairs = [
      (i, j)
      for i, j in align
      if i != -1 and j != -1 and i < len(ref_spks) and j < len(hyp_spks)
  ]
  wder_den = len(aligned_pairs)
  if wder_den == 0:
    wder_num = 0
  else:
    max_spk = max(max(ref_spks, default=1), max(hyp_spks, default=1))
    cost_mat = np.zeros((max_spk, max_spk), dtype=np.int64)
    for i, j in aligned_pairs:
      cost_mat[ref_spks[i] - 1, hyp_spks[j] - 1] += 1
    r_ind, c_ind = optimize.linear_sum_assignment(cost_mat, maximize=True)
    correct_spk = int(cost_mat[r_ind, c_ind].sum())
    wder_num = wder_den - correct_spk

  # 2. cpWER via pairwise speaker WER matrix + Hungarian matching
  cpwer_den = len(ref_words)
  r_spk_map: Dict[int, List[str]] = {}
  for w, s in zip(ref_words, ref_spks):
    r_spk_map.setdefault(s, []).append(w)
  h_spk_map: Dict[int, List[str]] = {}
  for w, s in zip(hyp_words, hyp_spks):
    h_spk_map.setdefault(s, []).append(w)

  k_max = max(
      max(r_spk_map.keys(), default=1), max(h_spk_map.keys(), default=1)
  )
  cp_cost = np.zeros((k_max, k_max), dtype=np.int64)
  for r_s in range(1, k_max + 1):
    r_words_s = r_spk_map.get(r_s, [])
    r_len = len(r_words_s)
    for h_s in range(1, k_max + 1):
      h_words_s = h_spk_map.get(h_s, [])
      h_len = len(h_words_s)
      if r_len == 0:
        cp_cost[r_s - 1, h_s - 1] = h_len
      elif h_len == 0:
        cp_cost[r_s - 1, h_s - 1] = r_len
      else:
        cp_cost[r_s - 1, h_s - 1] = alignment.levenshtein_distance(
            r_words_s, h_words_s
        )

  r_ind, c_ind = optimize.linear_sum_assignment(cp_cost, maximize=False)
  cpwer_num = int(cp_cost[r_ind, c_ind].sum())

  # 3. Speaker count absolute error
  ref_spk_cnt = len(set(ref_spks)) if ref_spks else 0
  hyp_spk_cnt = len(set(hyp_spks)) if hyp_spks else 0
  spk_cnt_err = float(abs(ref_spk_cnt - hyp_spk_cnt))

  return {
      "wer_num": wer_num,
      "wer_den": wer_den,
      "wder_num": wder_num,
      "wder_den": wder_den,
      "cpwer_num": cpwer_num,
      "cpwer_den": cpwer_den,
      "spk_cnt_err": spk_cnt_err,
      "WER": float(wer_num) / max(1, wer_den),
      "WDER": float(wder_num) / max(1, wder_den),
      "cpWER": float(cpwer_num) / max(1, cpwer_den),
      "SpkCntMAE": spk_cnt_err,
  }


def evaluate_json_dict(
    data_dict: Dict[str, Any],
    ref_text_field: str = "ref_text",
    hyp_text_field: str = "hyp_text",
    ref_spk_field: str = "ref_spk",
    hyp_spk_field: str = "hyp_spk_llm",
) -> Dict[str, Any]:
  """Computes micro WER, WDER, cpWER, and macro SpkCntMAE across utterances."""
  utts = data_dict.get("utterances", [])
  if not utts:
    return {
        "WER": 0.0,
        "WDER": 0.0,
        "cpWER": 0.0,
        "SpkCntMAE": 0.0,
        "WER(%)": 0.0,
        "WDER(%)": 0.0,
        "cpWER(%)": 0.0,
        "NumUtterances": 0,
        "utterances": [],
    }

  tot_wer_num = 0
  tot_wer_den = 0
  tot_wder_num = 0
  tot_wder_den = 0
  tot_cpwer_num = 0
  tot_cpwer_den = 0
  tot_spk_err = 0.0
  utt_stats: List[Dict[str, Any]] = []

  for utt in utts:
    if hyp_text_field not in utt:
      raise ValueError(
          f"Missing required field '{hyp_text_field}' in utterance "
          f"'{utt.get('utterance_id', '')}'."
      )
    ref_t = utt.get(ref_text_field, "")
    hyp_t = utt[hyp_text_field]
    ref_s = utt.get(ref_spk_field, "")
    hyp_s = utt.get(hyp_spk_field, utt.get("hyp_spk", ""))
    st = evaluate_utterance(ref_t, hyp_t, ref_s, hyp_s)
    st["utterance_id"] = utt.get("utterance_id", "")
    utt_stats.append(st)

    tot_wer_num += st["wer_num"]
    tot_wer_den += st["wer_den"]
    tot_wder_num += st["wder_num"]
    tot_wder_den += st["wder_den"]
    tot_cpwer_num += st["cpwer_num"]
    tot_cpwer_den += st["cpwer_den"]
    tot_spk_err += st["spk_cnt_err"]

  wer = float(tot_wer_num) / max(1, tot_wer_den)
  wder = float(tot_wder_num) / max(1, tot_wder_den)
  cpwer = float(tot_cpwer_num) / max(1, tot_cpwer_den)
  mae = float(tot_spk_err) / max(1, len(utts))

  return {
      "WER": wer,
      "WDER": wder,
      "cpWER": cpwer,
      "SpkCntMAE": round(mae, 4),
      "WER(%)": round(wer * 100.0, 2),
      "WDER(%)": round(wder * 100.0, 2),
      "cpWER(%)": round(cpwer * 100.0, 2),
      "NumUtterances": len(utts),
      "utterances": utt_stats,
  }


def evaluate_json_file(
    json_path: str,
    ref_text_field: str = "ref_text",
    hyp_text_field: str = "hyp_text",
    ref_spk_field: str = "ref_spk",
    hyp_spk_field: str = "hyp_spk_llm",
) -> Dict[str, Any]:
  """Loads a JSON dataset file and computes official Hungarian metrics."""
  with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)
  return evaluate_json_dict(
      data,
      ref_text_field=ref_text_field,
      hyp_text_field=hyp_text_field,
      ref_spk_field=ref_spk_field,
      hyp_spk_field=hyp_spk_field,
  )


def bootstrap_paired_ci(
    utt_stats_a: Sequence[Dict[str, Any]],
    utt_stats_b: Sequence[Dict[str, Any]],
    num_resamples: int = 10000,
    seed: int = 42,
    num_samples: int = 0,
) -> Dict[str, Any]:
  """Computes paired bootstrap 95% CIs and two-sided p-values (A - B)."""
  if num_samples > 0:
    num_resamples = num_samples
  if len(utt_stats_a) != len(utt_stats_b):
    raise ValueError(
        "Paired bootstrap requires equal utterance counts "
        f"({len(utt_stats_a)} vs {len(utt_stats_b)})."
    )
  n_utts = len(utt_stats_a)
  if n_utts == 0:
    return {}

  ids_a = [u.get("utterance_id") for u in utt_stats_a]
  ids_b = [u.get("utterance_id") for u in utt_stats_b]
  if any(ids_a) and any(ids_b) and ids_a != ids_b:
    raise ValueError(
        "Paired bootstrap utterance_id ordering mismatch between A and B."
    )

  mat_a = np.array(
      [
          [
              u["wder_num"],
              u["wder_den"],
              u["cpwer_num"],
              u["cpwer_den"],
              u["spk_cnt_err"],
          ]
          for u in utt_stats_a
      ],
      dtype=np.float64,
  )
  mat_b = np.array(
      [
          [
              u["wder_num"],
              u["wder_den"],
              u["cpwer_num"],
              u["cpwer_den"],
              u["spk_cnt_err"],
          ]
          for u in utt_stats_b
      ],
      dtype=np.float64,
  )

  rng = np.random.default_rng(seed)
  indices = rng.integers(0, n_utts, size=(num_resamples, n_utts))
  sum_a = mat_a[indices].sum(axis=1)
  sum_b = mat_b[indices].sum(axis=1)

  wder_a = 100.0 * sum_a[:, 0] / np.maximum(sum_a[:, 1], 1.0)
  wder_b = 100.0 * sum_b[:, 0] / np.maximum(sum_b[:, 1], 1.0)
  cpwer_a = 100.0 * sum_a[:, 2] / np.maximum(sum_a[:, 3], 1.0)
  cpwer_b = 100.0 * sum_b[:, 2] / np.maximum(sum_b[:, 3], 1.0)

  diff_wder = wder_a - wder_b
  diff_cpwer = cpwer_a - cpwer_b

  def _summarize(diff: np.ndarray, pt_a: float, pt_b: float) -> Dict[str, Any]:
    ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
    p_pos = float(np.mean(diff >= 0.0))
    p_neg = float(np.mean(diff <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "point_a": round(float(pt_a), 2),
        "point_b": round(float(pt_b), 2),
        "point_diff": round(float(pt_a - pt_b), 2),
        "ci_95_low": round(float(ci_low), 2),
        "ci_95_high": round(float(ci_high), 2),
        "p_value_two_sided": round(float(p_two), 5),
    }

  tot_a = mat_a.sum(axis=0)
  tot_b = mat_b.sum(axis=0)
  pt_wder_a = float(100.0 * tot_a[0] / max(tot_a[1], 1.0))
  pt_wder_b = float(100.0 * tot_b[0] / max(tot_b[1], 1.0))
  pt_cpwer_a = float(100.0 * tot_a[2] / max(tot_a[3], 1.0))
  pt_cpwer_b = float(100.0 * tot_b[2] / max(tot_b[3], 1.0))

  return {
      "comparison": "A - B",
      "WDER": _summarize(diff_wder, pt_wder_a, pt_wder_b),
      "cpWER": _summarize(diff_cpwer, pt_cpwer_a, pt_cpwer_b),
  }


compute_utterance_metrics = evaluate_utterance


def compute_corpus_metrics(
    utterances_or_dict: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    ref_text_field: str = "ref_text",
    hyp_text_field: str = "hyp_text",
    ref_spk_field: str = "ref_spk",
    hyp_spk_field: str = "hyp_spk_llm",
    baseline_spk_field: str = "hyp_spk",
    bootstrap_samples: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
  """Computes corpus-level micro WER, WDER, cpWER, SpkCntMAE, and CIs."""
  if isinstance(utterances_or_dict, dict):
    data_dict = utterances_or_dict
  else:
    data_dict = {"utterances": list(utterances_or_dict)}
  res = evaluate_json_dict(
      data_dict,
      ref_text_field=ref_text_field,
      hyp_text_field=hyp_text_field,
      ref_spk_field=ref_spk_field,
      hyp_spk_field=hyp_spk_field,
  )
  utts = data_dict.get("utterances", [])
  if bootstrap_samples > 0 and utts:
    base_eval = evaluate_json_dict(
        data_dict,
        ref_text_field=ref_text_field,
        hyp_text_field=hyp_text_field,
        ref_spk_field=ref_spk_field,
        hyp_spk_field=baseline_spk_field,
    )
    res["bootstrap_ci"] = bootstrap_paired_ci(
        res["utterances"],
        base_eval["utterances"],
        num_resamples=bootstrap_samples,
        seed=seed,
    )
    res["bootstrap_ci"]["comparison"] = (
        f"{hyp_spk_field} - {baseline_spk_field}"
    )
  return res


def _merge_intervals(
    intervals: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
  """Merges overlapping or touching [start, end] intervals."""
  valid = sorted(
      (float(s), float(e)) for s, e in intervals if float(e) - float(s) > _EPS
  )
  if not valid:
    return []
  merged = [valid[0]]
  for s, e in valid[1:]:
    ps, pe = merged[-1]
    if s <= pe + _EPS:
      merged[-1] = (ps, max(pe, e))
    else:
      merged.append((s, e))
  return merged


def _intervals_duration(intervals: Sequence[Tuple[float, float]]) -> float:
  """Returns total duration of disjoint [start, end] intervals."""
  return float(sum(max(0.0, e - s) for s, e in intervals))


def _intersect_intervals(
    a: Sequence[Tuple[float, float]],
    b: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
  """Intersects two sorted disjoint interval lists in O(|a| + |b|)."""
  out: List[Tuple[float, float]] = []
  i, j = 0, 0
  na, nb = len(a), len(b)
  while i < na and j < nb:
    s = max(a[i][0], b[j][0])
    e = min(a[i][1], b[j][1])
    if e - s > _EPS:
      out.append((s, e))
    if a[i][1] < b[j][1]:
      i += 1
    else:
      j += 1
  return out


def _subtract_intervals(
    base: Sequence[Tuple[float, float]],
    excl: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
  """Subtracts sorted disjoint `excl` intervals from `base` intervals."""
  if not base or not excl:
    return list(base)
  out: List[Tuple[float, float]] = []
  j = 0
  ne = len(excl)
  for bs, be in base:
    cur = bs
    while j < ne and excl[j][1] <= cur + _EPS:
      j += 1
    k = j
    while k < ne and excl[k][0] < be - _EPS:
      es, ee = excl[k]
      if es > cur + _EPS:
        out.append((cur, min(es, be)))
      cur = max(cur, ee)
      if cur >= be - _EPS:
        break
      k += 1
    if cur < be - _EPS:
      out.append((cur, be))
  return out


def _normalize_segment_list(
    segments: Sequence[Any],
) -> List[Tuple[float, float, str]]:
  """Coerces SpeakerTurn, (start, end, spk) tuple, or dict into tuples."""
  out: List[Tuple[float, float, str]] = []
  for seg in segments:
    if isinstance(seg, (tuple, list)):
      s, e, spk = float(seg[0]), float(seg[1]), str(seg[2])
    elif isinstance(seg, dict):
      s = float(seg.get("start", 0.0))
      e = float(seg.get("end", 0.0))
      spk = str(seg.get("speaker", "1"))
    else:
      s = float(getattr(seg, "start", 0.0))
      e = float(getattr(seg, "end", 0.0))
      spk = str(getattr(seg, "speaker", "1"))
    if e - s > _EPS:
      out.append((s, e, spk))
  return out


def _group_by_speaker(
    segments: Sequence[Tuple[float, float, str]],
) -> Dict[str, List[Tuple[float, float]]]:
  by_spk: Dict[str, List[Tuple[float, float]]] = {}
  for s, e, spk in segments:
    if e - s > _EPS:
      by_spk.setdefault(str(spk), []).append((float(s), float(e)))
  return {spk: _merge_intervals(ivs) for spk, ivs in by_spk.items()}


def _find_overlap_regions(
    ref_segments: Sequence[Tuple[float, float, str]],
) -> List[Tuple[float, float]]:
  """Returns intervals where >= 2 raw reference segments overlap."""
  events: List[Tuple[float, int]] = []
  for s, e, _ in ref_segments:
    if e - s > _EPS:
      events.append((float(s), 1))
      events.append((float(e), -1))
  events.sort(key=lambda x: (x[0], x[1]))
  active = 0
  ov_start: Optional[float] = None
  out: List[Tuple[float, float]] = []
  idx = 0
  n = len(events)
  while idx < n:
    t = events[idx][0]
    while idx < n and abs(events[idx][0] - t) <= _EPS:
      active += events[idx][1]
      idx += 1
    if active >= 2 and ov_start is None:
      ov_start = t
    elif active < 2 and ov_start is not None:
      if t - ov_start > _EPS:
        out.append((ov_start, t))
      ov_start = None
  return _merge_intervals(out)


def _build_scoring_uem(
    ref_segments: Sequence[Tuple[float, float, str]],
    hyp_segments: Sequence[Tuple[float, float, str]],
    uem: Optional[Sequence[Tuple[float, float]]] = None,
    collar_each_side: float = 0.0,
    skip_overlap: bool = False,
) -> List[Tuple[float, float]]:
  """Computes exact scoring UEM matching NIST md-eval & pyannote.metrics."""
  if uem is not None:
    base_uem = _merge_intervals(uem)
  else:
    all_ends = [e for _, e, _ in ref_segments] + [e for _, e, _ in hyp_segments]
    max_t = max(all_ends) if all_ends else 0.0
    base_uem = [(0.0, max_t)] if max_t > _EPS else []
  if not base_uem:
    return []

  excl: List[Tuple[float, float]] = []
  if collar_each_side > _EPS and ref_segments:
    for s, e, _ in ref_segments:
      if e - s <= _EPS:
        continue
      excl.append((s - collar_each_side, s + collar_each_side))
      excl.append((e - collar_each_side, e + collar_each_side))
  if skip_overlap and ref_segments:
    excl.extend(_find_overlap_regions(ref_segments))
  if not excl:
    return base_uem
  return _subtract_intervals(base_uem, _merge_intervals(excl))


def parse_rttm(
    rttm_text_or_path: str,
) -> Dict[str, List[Tuple[float, float, str]]]:
  """Parses NIST RTTM text or file into `{recording_id: [(s, e, spk)]}`."""
  if "\n" not in rttm_text_or_path and os.path.isfile(rttm_text_or_path):
    with open(rttm_text_or_path, "r", encoding="utf-8") as f:
      lines = f.read().splitlines()
  else:
    lines = rttm_text_or_path.splitlines()

  by_rec: Dict[str, List[Tuple[float, float, str]]] = {}
  for raw in lines:
    line = raw.strip()
    if not line or line.startswith("#"):
      continue
    parts = line.split()
    if len(parts) < 8 or parts[0].upper() != "SPEAKER":
      continue
    rec_id = parts[1]
    start = float(parts[3])
    dur = float(parts[4])
    spk = parts[7]
    if dur > _EPS:
      by_rec.setdefault(rec_id, []).append((start, start + dur, spk))
  return by_rec


def parse_uem(uem_text_or_path: str) -> Dict[str, List[Tuple[float, float]]]:
  """Parses NIST UEM text or file into `{recording_id: [(start, end)]}`."""
  if "\n" not in uem_text_or_path and os.path.isfile(uem_text_or_path):
    with open(uem_text_or_path, "r", encoding="utf-8") as f:
      lines = f.read().splitlines()
  else:
    lines = uem_text_or_path.splitlines()

  by_rec: Dict[str, List[Tuple[float, float]]] = {}
  for raw in lines:
    line = raw.strip()
    if not line or line.startswith("#"):
      continue
    parts = line.split()
    if len(parts) < 4:
      continue
    rec_id = parts[0]
    start = float(parts[2])
    end = float(parts[3])
    if end - start > _EPS:
      by_rec.setdefault(rec_id, []).append((start, end))
  return {rec: _merge_intervals(ivs) for rec, ivs in by_rec.items()}


def evaluate_der_jer(
    ref_segments: Sequence[Any],
    hyp_segments: Sequence[Any],
    uem: Optional[Sequence[Tuple[float, float]]] = None,
    collar_each_side: float = 0.0,
    skip_overlap: bool = False,
) -> Dict[str, Any]:
  """Computes exact continuous-time DER and JER for a single recording.

  Args:
    ref_segments: Reference turns as SpeakerTurn, `(start, end, spk)`, or dict.
    hyp_segments: Hypothesis turns in the same formats.
    uem: Optional list of `(start, end)` evaluation intervals in seconds.
    collar_each_side: Forgiveness collar on each side of reference boundaries
      (`0.25` removes `[t - 0.25, t + 0.25]`, matching NIST `md-eval -c 0.25`,
      `dscore --collar 0.25`, and `pyannote.metrics` `collar=0.5`).
    skip_overlap: If True, excludes reference overlap regions from scoring.

  Returns:
    Dictionary with fractional `DER`, `MISS`, `FA`, `CONF`, `JER`, percentage
    views (`DER(%)`, etc.), and exact additive durations for corpus aggregation.
  """
  ref_t = _normalize_segment_list(ref_segments)
  hyp_t = _normalize_segment_list(hyp_segments)
  scoring_uem = _build_scoring_uem(
      ref_t,
      hyp_t,
      uem=uem,
      collar_each_side=float(collar_each_side),
      skip_overlap=bool(skip_overlap),
  )

  ref_by_spk_raw = _group_by_speaker(ref_t)
  hyp_by_spk_raw = _group_by_speaker(hyp_t)
  ref_by_spk: Dict[str, List[Tuple[float, float]]] = {}
  for spk, ivs in ref_by_spk_raw.items():
    clipped = _intersect_intervals(ivs, scoring_uem)
    if clipped:
      ref_by_spk[spk] = clipped
  hyp_by_spk: Dict[str, List[Tuple[float, float]]] = {}
  for spk, ivs in hyp_by_spk_raw.items():
    clipped = _intersect_intervals(ivs, scoring_uem)
    if clipped:
      hyp_by_spk[spk] = clipped

  ref_labels = sorted(ref_by_spk.keys())
  hyp_labels = sorted(hyp_by_spk.keys())
  nr_spk = len(ref_labels)
  nh_spk = len(hyp_labels)

  cooccur = np.zeros((nr_spk, nh_spk), dtype=np.float64)
  for ri, r_lbl in enumerate(ref_labels):
    r_ivs = ref_by_spk[r_lbl]
    for hi, h_lbl in enumerate(hyp_labels):
      cooccur[ri, hi] = _intervals_duration(
          _intersect_intervals(r_ivs, hyp_by_spk[h_lbl])
      )

  hyp_to_ref: Dict[str, str] = {}
  ref_to_hyp: Dict[str, str] = {}
  if nr_spk > 0 and nh_spk > 0:
    row_ind, col_ind = optimize.linear_sum_assignment(cooccur, maximize=True)
    for ri, hi in zip(row_ind, col_ind):
      if cooccur[ri, hi] > _EPS:
        r_lbl = ref_labels[int(ri)]
        h_lbl = hyp_labels[int(hi)]
        hyp_to_ref[h_lbl] = r_lbl
        ref_to_hyp[r_lbl] = h_lbl

  events: List[Tuple[float, int, str, int]] = []
  for r_lbl, ivs in ref_by_spk.items():
    for s, e in ivs:
      events.append((s, 1, r_lbl, 1))
      events.append((e, 1, r_lbl, -1))
  for h_lbl, ivs in hyp_by_spk.items():
    mapped = hyp_to_ref.get(h_lbl, f"__unmapped_hyp__{h_lbl}")
    for s, e in ivs:
      events.append((s, 0, mapped, 1))
      events.append((e, 0, mapped, -1))
  events.sort(key=lambda x: x[0])

  active_ref: set[str] = set()
  active_hyp: set[str] = set()
  total_sec = 0.0
  correct_sec = 0.0
  miss_sec = 0.0
  fa_sec = 0.0
  conf_sec = 0.0

  idx = 0
  n_ev = len(events)
  prev_t: Optional[float] = None
  while idx < n_ev:
    t = events[idx][0]
    if prev_t is not None and t - prev_t > _EPS:
      dur = t - prev_t
      nr = len(active_ref)
      nh = len(active_hyp)
      if nr > 0 or nh > 0:
        n_match = len(active_ref & active_hyp)
        total_sec += dur * nr
        correct_sec += dur * n_match
        miss_sec += dur * max(0, nr - nh)
        fa_sec += dur * max(0, nh - nr)
        conf_sec += dur * (min(nr, nh) - n_match)
    while idx < n_ev and abs(events[idx][0] - t) <= _EPS:
      _, is_ref, lbl, delta = events[idx]
      target = active_ref if is_ref else active_hyp
      if delta > 0:
        target.add(lbl)
      else:
        target.discard(lbl)
      idx += 1
    prev_t = t

  err_sec = miss_sec + fa_sec + conf_sec
  der = (
      err_sec / total_sec
      if total_sec > _EPS
      else (0.0 if err_sec <= _EPS else 1.0)
  )
  miss_r_tot = miss_sec / total_sec if total_sec > _EPS else 0.0
  fa_r_tot = fa_sec / total_sec if total_sec > _EPS else 0.0
  conf_r_tot = conf_sec / total_sec if total_sec > _EPS else 0.0

  jer_spk_error_sum = 0.0
  jer_spk_count = nr_spk
  for ri, r_lbl in enumerate(ref_labels):
    h_lbl = ref_to_hyp.get(r_lbl)
    if h_lbl is None:
      jer_r = 1.0
    else:
      r_dur = _intervals_duration(ref_by_spk[r_lbl])
      h_dur = _intervals_duration(hyp_by_spk[h_lbl])
      hi = hyp_labels.index(h_lbl)
      inter = float(cooccur[ri, hi])
      union = r_dur + h_dur - inter
      if union > _EPS:
        jer_r = ((h_dur - inter) + (r_dur - inter)) / union
      else:
        jer_r = 0.0
    jer_spk_error_sum += jer_r
  jer = jer_spk_error_sum / jer_spk_count if jer_spk_count > 0 else 0.0

  return {
      "DER": float(der),
      "MISS": float(miss_r_tot),
      "FA": float(fa_r_tot),
      "CONF": float(conf_r_tot),
      "JER": float(jer),
      "DER(%)": round(100.0 * float(der), 2),
      "MISS(%)": round(100.0 * float(miss_r_tot), 2),
      "FA(%)": round(100.0 * float(fa_r_tot), 2),
      "CONF(%)": round(100.0 * float(conf_r_tot), 2),
      "JER(%)": round(100.0 * float(jer), 2),
      "total_sec": float(total_sec),
      "correct_sec": float(correct_sec),
      "miss_sec": float(miss_sec),
      "fa_sec": float(fa_sec),
      "conf_sec": float(conf_sec),
      "jer_spk_error_sum": float(jer_spk_error_sum),
      "jer_spk_count": int(jer_spk_count),
      "ref_spk_count": int(nr_spk),
      "hyp_spk_count": int(nh_spk),
  }


def aggregate_der_jer(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
  """Micro-aggregates DER and speaker-weighted JER across recordings."""
  tot = float(sum(r["total_sec"] for r in records))
  miss = float(sum(r["miss_sec"] for r in records))
  fa = float(sum(r["fa_sec"] for r in records))
  conf = float(sum(r["conf_sec"] for r in records))
  j_err = float(sum(r["jer_spk_error_sum"] for r in records))
  j_cnt = int(sum(r["jer_spk_count"] for r in records))
  der = (miss + fa + conf) / max(_EPS, tot) if tot > _EPS else 0.0
  jer = j_err / max(1, j_cnt) if j_cnt > 0 else 0.0
  return {
      "DER": float(der),
      "MISS": float(miss / max(_EPS, tot)) if tot > _EPS else 0.0,
      "FA": float(fa / max(_EPS, tot)) if tot > _EPS else 0.0,
      "CONF": float(conf / max(_EPS, tot)) if tot > _EPS else 0.0,
      "JER": float(jer),
      "DER(%)": round(100.0 * der, 2),
      "MISS(%)": round(100.0 * miss / max(_EPS, tot), 2) if tot > _EPS else 0.0,
      "FA(%)": round(100.0 * fa / max(_EPS, tot), 2) if tot > _EPS else 0.0,
      "CONF(%)": round(100.0 * conf / max(_EPS, tot), 2) if tot > _EPS else 0.0,
      "JER(%)": round(100.0 * jer, 2),
      "total_sec": round(tot, 2),
      "jer_spk_count": j_cnt,
      "NumRecordings": len(records),
  }


def evaluate_rttm_files(
    ref_rttm: str,
    hyp_rttm: str,
    uem: Optional[str] = None,
    collar_each_side: float = 0.0,
    skip_overlap: bool = False,
) -> Dict[str, Any]:
  """Computes exact corpus DER and JER from RTTM files or RTTM strings."""
  ref_map = parse_rttm(ref_rttm)
  hyp_map = parse_rttm(hyp_rttm)
  uem_map = parse_uem(uem) if uem else {}
  rec_ids = sorted(set(ref_map.keys()) | set(hyp_map.keys()))
  per_rec: List[Dict[str, Any]] = []
  for rec_id in rec_ids:
    rec_res = evaluate_der_jer(
        ref_map.get(rec_id, []),
        hyp_map.get(rec_id, []),
        uem=uem_map.get(rec_id),
        collar_each_side=collar_each_side,
        skip_overlap=skip_overlap,
    )
    rec_res["recording_id"] = rec_id
    per_rec.append(rec_res)
  agg = aggregate_der_jer(per_rec)
  agg["collar_each_side"] = float(collar_each_side)
  agg["skip_overlap"] = bool(skip_overlap)
  agg["recordings"] = per_rec
  return agg


def bootstrap_paired_der_jer_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    num_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
  """Computes paired bootstrap 95% CIs and p-values for DER & JER (A - B)."""
  if len(recs_a) != len(recs_b):
    raise ValueError(
        "Paired DER/JER bootstrap requires equal recording counts "
        f"({len(recs_a)} vs {len(recs_b)})."
    )
  n_rec = len(recs_a)
  if n_rec == 0:
    return {}

  mat_a = np.array(
      [
          [
              r["miss_sec"],
              r["fa_sec"],
              r["conf_sec"],
              r["total_sec"],
              r["jer_spk_error_sum"],
              r["jer_spk_count"],
          ]
          for r in recs_a
      ],
      dtype=np.float64,
  )
  mat_b = np.array(
      [
          [
              r["miss_sec"],
              r["fa_sec"],
              r["conf_sec"],
              r["total_sec"],
              r["jer_spk_error_sum"],
              r["jer_spk_count"],
          ]
          for r in recs_b
      ],
      dtype=np.float64,
  )
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, n_rec, size=(num_resamples, n_rec))
  sa = mat_a[idx].sum(axis=1)
  sb = mat_b[idx].sum(axis=1)
  der_a = 100.0 * (sa[:, 0] + sa[:, 1] + sa[:, 2]) / np.maximum(_EPS, sa[:, 3])
  der_b = 100.0 * (sb[:, 0] + sb[:, 1] + sb[:, 2]) / np.maximum(_EPS, sb[:, 3])
  jer_a = 100.0 * sa[:, 4] / np.maximum(1.0, sa[:, 5])
  jer_b = 100.0 * sb[:, 4] / np.maximum(1.0, sb[:, 5])

  def _summ(diff: np.ndarray, pt_a: float, pt_b: float) -> Dict[str, Any]:
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p_pos = float(np.mean(diff >= 0.0))
    p_neg = float(np.mean(diff <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "point_a": round(float(pt_a), 2),
        "point_b": round(float(pt_b), 2),
        "point_diff": round(float(pt_a - pt_b), 2),
        "ci_95_low": round(float(lo), 2),
        "ci_95_high": round(float(hi), 2),
        "p_value_two_sided": round(float(p_two), 5),
    }

  ta = mat_a.sum(axis=0)
  tb = mat_b.sum(axis=0)
  pt_der_a = 100.0 * (ta[0] + ta[1] + ta[2]) / max(_EPS, ta[3])
  pt_der_b = 100.0 * (tb[0] + tb[1] + tb[2]) / max(_EPS, tb[3])
  pt_jer_a = 100.0 * ta[4] / max(1.0, ta[5])
  pt_jer_b = 100.0 * tb[4] / max(1.0, tb[5])
  return {
      "comparison": "A - B",
      "DER": _summ(der_a - der_b, pt_der_a, pt_der_b),
      "JER": _summ(jer_a - jer_b, pt_jer_a, pt_jer_b),
  }
