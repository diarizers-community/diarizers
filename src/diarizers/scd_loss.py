"""Apache-2.0 PyTorch ScdLoss for Speaker Change Detection (arXiv:2211.06482).

Implements the token-level False-Alarm / False-Rejection (FA/FR) weighted loss
and edit-distance expected risk formulation for joint ASR + speaker-change
detection (``<st>`` token emission), ready for fine-tuning Whisper or other
Hugging Face ``transformers`` encoder-decoder models.

Reference:
  G. Zhao, Q. Wang, H. Lu, Y. Huang, and I. Lopez Moreno,
  "Augmenting Transformer-Transducer Based Speaker Change Detection With
  Token-Level Training Loss," IEEE ICASSP 2023 (arXiv:2211.06482).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, List, Tuple, Union

try:
  import torch
  import torch.nn as nn
  import torch.nn.functional as F
except ImportError:  # pragma: no cover
  torch = None  # type: ignore

  class _DummyModule:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      pass

  class _DummyNN:
    Module = _DummyModule

  nn = _DummyNN()  # type: ignore
  F = None  # type: ignore


def weighted_scd_edit_distance(
    ref_ids: Sequence[int],
    hyp_ids: Sequence[int],
    scd_token_id: int,
    fa_cost: float = 1.0,
    fr_cost: float = 2.0,
    word_cost: float = 0.1,
) -> Tuple[float, int, int, int]:
  """Computes SCD-weighted Levenshtein cost and ``(fa, fr, ref_scd)`` counts.

  Penalizes:
    - False alarm (inserting ``<st>`` or substituting a lexical token with
      ``<st>``) by ``fa_cost``.
    - False rejection (deleting ``<st>`` or substituting ``<st>`` with a
      lexical token) by ``fr_cost``.
    - Lexical token edits by ``word_cost``.

  Returns:
    ``(total_cost, scd_fa_count, scd_fr_count, total_ref_scd)``.
  """
  r = list(ref_ids)
  h = list(hyp_ids)
  m, n = len(r), len(h)
  ref_scd_cnt = sum(1 for tok in r if tok == scd_token_id)

  # DP tables storing (cost, fa, fr)
  dp: List[List[Tuple[float, int, int]]] = [
      [(0.0, 0, 0)] * (n + 1) for _ in range(m + 1)
  ]
  for i in range(1, m + 1):
    prev_c, prev_fa, prev_fr = dp[i - 1][0]
    if r[i - 1] == scd_token_id:
      dp[i][0] = (prev_c + fr_cost, prev_fa, prev_fr + 1)
    else:
      dp[i][0] = (prev_c + word_cost, prev_fa, prev_fr)
  for j in range(1, n + 1):
    prev_c, prev_fa, prev_fr = dp[0][j - 1]
    if h[j - 1] == scd_token_id:
      dp[0][j] = (prev_c + fa_cost, prev_fa + 1, prev_fr)
    else:
      dp[0][j] = (prev_c + word_cost, prev_fa, prev_fr)

  for i in range(1, m + 1):
    r_tok = r[i - 1]
    r_is_scd = r_tok == scd_token_id
    for j in range(1, n + 1):
      h_tok = h[j - 1]
      h_is_scd = h_tok == scd_token_id

      # Substitution / match
      sc, sfa, sfr = dp[i - 1][j - 1]
      if r_tok == h_tok:
        sub_cand = (sc, sfa, sfr)
      elif r_is_scd and not h_is_scd:
        sub_cand = (sc + fr_cost + word_cost, sfa, sfr + 1)
      elif h_is_scd and not r_is_scd:
        sub_cand = (sc + fa_cost + word_cost, sfa + 1, sfr)
      else:
        sub_cand = (sc + word_cost, sfa, sfr)

      # Deletion from ref
      dc, dfa, dfr = dp[i - 1][j]
      if r_is_scd:
        del_cand = (dc + fr_cost, dfa, dfr + 1)
      else:
        del_cand = (dc + word_cost, dfa, dfr)

      # Insertion into hyp
      ic, ifa, ifr = dp[i][j - 1]
      if h_is_scd:
        ins_cand = (ic + fa_cost, ifa + 1, ifr)
      else:
        ins_cand = (ic + word_cost, ifa, ifr)

      best = sub_cand
      if del_cand[0] < best[0]:
        best = del_cand
      if ins_cand[0] < best[0]:
        best = ins_cand
      dp[i][j] = best

  tot_cost, fa_cnt, fr_cnt = dp[m][n]
  return float(tot_cost), int(fa_cnt), int(fr_cnt), int(ref_scd_cnt)


def compute_scd_metrics(
    ref_tokens: Sequence[Any],
    hyp_tokens: Sequence[Any],
    scd_token: Any = "<st>",
    word_tolerance: int = 0,
) -> Dict[str, float]:
  """Computes exact token-aligned SCD Precision, Recall, F1, FA, and FR.

  Aligns lexical words via Levenshtein DP and checks whether each predicted
  ``<st>`` boundary falls within ``word_tolerance`` words of a reference
  ``<st>`` boundary (default ``0`` = exact word boundary match).
  """
  def _extract_words_and_turns(
      seq: Sequence[Any],
  ) -> Tuple[List[Any], List[int]]:
    words: List[Any] = []
    turns: List[int] = []
    for tok in seq:
      if tok == scd_token:
        if words and (not turns or turns[-1] != len(words)):
          turns.append(len(words))
      else:
        words.append(tok)
    return words, turns

  ref_w, ref_t = _extract_words_and_turns(ref_tokens)
  hyp_w, hyp_t = _extract_words_and_turns(hyp_tokens)

  # Map hyp word positions -> ref word positions via standard Levenshtein DP.
  m, n = len(ref_w), len(hyp_w)
  dp = [[0] * (n + 1) for _ in range(m + 1)]
  for i in range(1, m + 1):
    dp[i][0] = i
  for j in range(1, n + 1):
    dp[0][j] = j
  for i in range(1, m + 1):
    for j in range(1, n + 1):
      sub = dp[i - 1][j - 1] + (0 if ref_w[i - 1] == hyp_w[j - 1] else 1)
      dp[i][j] = min(sub, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

  # Backtrace hyp boundary index -> ref boundary index
  hyp_to_ref: Dict[int, int] = {0: 0, n: m}
  i, j = m, n
  while i > 0 or j > 0:
    hyp_to_ref[j] = i
    if i > 0 and j > 0:
      cost = 0 if ref_w[i - 1] == hyp_w[j - 1] else 1
      if dp[i][j] == dp[i - 1][j - 1] + cost:
        i -= 1
        j -= 1
        continue
    if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
      i -= 1
    else:
      j -= 1
  hyp_to_ref[0] = 0

  mapped_hyp = [hyp_to_ref.get(pos, m) for pos in hyp_t]
  used_ref = set()
  tp = 0
  tol = max(0, int(word_tolerance))
  for h_pos in mapped_hyp:
    best_r = None
    best_dist = tol + 1
    for r_idx, r_pos in enumerate(ref_t):
      if r_idx in used_ref:
        continue
      d = abs(h_pos - r_pos)
      if d <= tol and d < best_dist:
        best_dist = d
        best_r = r_idx
    if best_r is not None:
      used_ref.add(best_r)
      tp += 1

  n_ref = len(ref_t)
  n_hyp = len(mapped_hyp)
  fp = n_hyp - tp
  fn = n_ref - tp
  precision = float(tp) / float(n_hyp) if n_hyp > 0 else (
      1.0 if n_ref == 0 else 0.0
  )
  recall = float(tp) / float(n_ref) if n_ref > 0 else (
      1.0 if n_hyp == 0 else 0.0
  )
  f1 = (
      2.0 * precision * recall / (precision + recall)
      if (precision + recall) > 0.0
      else 0.0
  )
  non_scd_ref = max(1, m - n_ref)
  fa_rate = float(fp) / float(non_scd_ref)
  fr_rate = float(fn) / float(max(1, n_ref)) if n_ref > 0 else 0.0
  return {
      "precision": precision,
      "recall": recall,
      "f1": f1,
      "fa_rate": fa_rate,
      "fr_rate": fr_rate,
      "tp": float(tp),
      "fp": float(fp),
      "fn": float(fn),
      "num_ref_turns": float(n_ref),
      "num_hyp_turns": float(n_hyp),
  }


class ScdLoss(nn.Module):
  """Token-level FA/FR weighted & expected-risk SCD loss (arXiv:2211.06482).

  Combines:
    1. Standard sequence cross-entropy ``L_ce`` over all valid target tokens.
    2. Token-level False-Rejection (FR) loss on target ``<st>`` positions:
       ``-log(p_t(<st>))``, weighted by ``fr_weight``.
    3. Token-level False-Alarm (FA) loss on non-``<st>`` target positions:
       ``-log(1 - p_t(<st>))``, weighted by ``fa_weight``.
    4. Differentiable expected edit-risk surrogate on ``<st>`` probability
       masses: ``(fa_weight * E[FA] + fr_weight * E[FR]) / Z``, weighted by
       ``expected_risk_weight``.

  Also provides ``compute_nbest_expected_risk`` for exact N-best MWER
  edit-distance expected risk training on beam-decoded hypotheses.
  """

  def __init__(
      self,
      scd_token_id: int,
      fr_weight: float = 2.0,
      fa_weight: float = 1.0,
      ce_weight: float = 1.0,
      expected_risk_weight: float = 0.25,
      word_edit_weight: float = 0.1,
      ignore_index: int = -100,
      label_smoothing: float = 0.0,
      eps: float = 1e-7,
  ):
    super().__init__()
    if int(scd_token_id) < 0:
      raise ValueError(
          f"scd_token_id must be non-negative, got {scd_token_id}."
      )
    self.scd_token_id = int(scd_token_id)
    self.fr_weight = float(fr_weight)
    self.fa_weight = float(fa_weight)
    self.ce_weight = float(ce_weight)
    self.expected_risk_weight = float(expected_risk_weight)
    self.word_edit_weight = float(word_edit_weight)
    self.ignore_index = int(ignore_index)
    self.label_smoothing = float(label_smoothing)
    self.eps = float(eps)

  def forward(
      self,
      logits: Any,
      labels: Any,
      return_components: bool = False,
  ) -> Union[Any, Dict[str, Any]]:
    """Computes ScdLoss from decoder ``logits (B, L, V)`` and ``labels (B, L)``.

    Args:
      logits: Raw unnormalized vocabulary logits of shape ``(B, L, V)`` or
        ``(N, V)``.
      labels: Target token IDs of shape ``(B, L)`` or ``(N,)`` with ignored
        positions masked by ``self.ignore_index`` (default ``-100``).
      return_components: If True, returns a dict containing ``loss``,
        ``ce_loss``, ``fr_loss``, ``fa_loss``, and ``expected_risk_loss``.
    """
    if torch is None:  # pragma: no cover
      raise ImportError("ScdLoss requires PyTorch (`pip install torch`).")

    if logits.ndim == 2:
      flat_logits = logits
      flat_labels = labels.reshape(-1)
    elif logits.ndim == 3:
      vocab = logits.shape[-1]
      flat_logits = logits.reshape(-1, vocab)
      flat_labels = labels.reshape(-1)
    else:
      raise ValueError(
          f"Expected 2D or 3D logits, got shape {tuple(logits.shape)}."
      )

    vocab_size = int(flat_logits.shape[-1])
    if self.scd_token_id >= vocab_size:
      raise ValueError(
          f"scd_token_id ({self.scd_token_id}) >= vocab_size ({vocab_size})."
      )

    valid_mask = flat_labels != self.ignore_index
    zero = flat_logits.sum() * 0.0
    if not bool(valid_mask.any()):
      if return_components:
        return {
            "loss": zero,
            "ce_loss": zero,
            "fr_loss": zero,
            "fa_loss": zero,
            "expected_risk_loss": zero,
        }
      return zero

    v_logits = flat_logits[valid_mask].float()
    v_labels = flat_labels[valid_mask].long()

    # 1. Standard ASR cross-entropy
    ce_loss = F.cross_entropy(
        v_logits,
        v_labels,
        label_smoothing=self.label_smoothing,
        reduction="mean",
    )

    # 2. Token-level probability of <st> via log_softmax for numerical stability
    log_probs = F.log_softmax(v_logits, dim=-1)
    log_p_scd = log_probs[:, self.scd_token_id]
    p_scd = torch.exp(log_p_scd).clamp(self.eps, 1.0 - self.eps)

    is_scd = v_labels == self.scd_token_id
    not_scd = ~is_scd

    if bool(is_scd.any()):
      fr_loss = (-log_p_scd[is_scd]).mean()
    else:
      fr_loss = zero

    if bool(not_scd.any()):
      # -log(1 - p_scd) penalizes false-alarm <st> probability mass
      fa_loss = (-torch.log((1.0 - p_scd[not_scd]).clamp(min=self.eps))).mean()
    else:
      fa_loss = zero

    # 3. Differentiable expected edit-risk over <st> emissions
    exp_fr = (1.0 - p_scd[is_scd]).sum() if bool(is_scd.any()) else zero
    exp_fa = p_scd[not_scd].sum() if bool(not_scd.any()) else zero
    n_valid = float(v_labels.numel())
    n_scd = float(is_scd.sum().item())
    denom = max(1.0, n_scd + 0.1 * n_valid)
    expected_risk_loss = (
        self.fr_weight * exp_fr + self.fa_weight * exp_fa
    ) / denom

    total_loss = (
        self.ce_weight * ce_loss
        + self.fr_weight * fr_loss
        + self.fa_weight * fa_loss
        + self.expected_risk_weight * expected_risk_loss
    )
    if return_components:
      return {
          "loss": total_loss,
          "ce_loss": ce_loss,
          "fr_loss": fr_loss,
          "fa_loss": fa_loss,
          "expected_risk_loss": expected_risk_loss,
      }
    return total_loss

  def compute_nbest_expected_risk(
      self,
      hyp_token_ids: Sequence[Sequence[int]],
      hyp_log_probs: Any,
      ref_token_ids: Sequence[int],
  ) -> Any:
    """Computes exact MWER edit-distance expected risk over N-best hypotheses.

    Args:
      hyp_token_ids: List of ``N`` decoded hypothesis token-ID sequences.
      hyp_log_probs: Differentiable tensor of shape ``(N,)`` holding sequence
        log-probabilities for each hypothesis.
      ref_token_ids: Ground-truth reference token-ID sequence containing
        ``self.scd_token_id`` at speaker turns.
    """
    if torch is None:  # pragma: no cover
      raise ImportError("ScdLoss requires PyTorch (`pip install torch`).")
    if len(hyp_token_ids) == 0:
      return hyp_log_probs.sum() * 0.0

    risks: List[float] = []
    for hyp in hyp_token_ids:
      cost, _, _, _ = weighted_scd_edit_distance(
          ref_token_ids,
          hyp,
          scd_token_id=self.scd_token_id,
          fa_cost=self.fa_weight,
          fr_cost=self.fr_weight,
          word_cost=self.word_edit_weight,
      )
      risks.append(cost)

    risk_t = torch.tensor(
        risks, dtype=hyp_log_probs.dtype, device=hyp_log_probs.device
    )
    post = torch.softmax(hyp_log_probs, dim=-1)
    # Subtract mean risk baseline (variance-reduced MWER gradient) while
    # preserving positive expected risk magnitude.
    baseline = risk_t.mean().detach()
    centered = torch.sum(post * (risk_t - baseline))
    return centered + baseline


def compute_whisper_scd_loss(
    model: Any,
    inputs: Dict[str, Any],
    scd_loss_fn: ScdLoss,
    return_outputs: bool = False,
) -> Union[Any, Tuple[Any, Any]]:
  """Drop-in Hugging Face ``Seq2SeqTrainer.compute_loss`` helper for Whisper.

  Usage inside a Hugging Face ``Seq2SeqTrainer`` subclass::

    class WhisperSCDTrainer(Seq2SeqTrainer):
      def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        return compute_whisper_scd_loss(
            model, inputs, self.scd_loss_fn, return_outputs=return_outputs
        )
  """
  labels = inputs["labels"]
  outputs = model(**inputs)
  loss = scd_loss_fn(outputs.logits, labels)
  if return_outputs:
    return loss, outputs
  return loss
