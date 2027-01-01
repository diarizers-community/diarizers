"""Low-latency online StreamingDiarizer using causal FlaxSegment.

Combines causal 50 Hz ``FlaxSegment`` (``fbank_conformer_causal``) sliding
context inference with incremental online speaker centroid tracking (cosine
threshold + Hungarian local-to-global assignment) and periodic drift-correcting
global re-clustering with Hungarian speaker-ID stabilization.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import optimize

try:
  import torch
  import torch.nn.functional as F
except ImportError:  # pragma: no cover
  torch = None  # type: ignore
  F = None  # type: ignore

from diarizers import configs
from diarizers import diarization
from diarizers import flaxsegment_backend
from diarizers import flaxspeaker_encoder
from diarizers import spectral
from diarizers import types


@dataclasses.dataclass
class StreamingConfig:
  """Configuration for chunk-by-chunk online speaker diarization."""

  sample_rate: int = 16000
  chunk_duration_sec: float = 1.0
  context_duration_sec: float = 10.0
  min_active_prob: float = 0.45
  overlap_threshold: float = 0.55
  min_embed_sec: float = 0.35
  target_embed_sec: float = 2.00
  min_spawn_sec: float = 1.00
  cosine_threshold: float = 0.22
  min_speakers: int = 1
  max_speakers: int = 8
  centroid_ema: float = 0.12
  recluster_interval_chunks: int = 10
  ward_merge_threshold: float = 0.50
  min_cluster_weight: float = 3.0
  max_history_embeddings: int = 200
  allow_overlap: bool = True


@dataclasses.dataclass
class StreamingChunkResult:
  """Incremental output emitted for each processed streaming audio chunk."""

  chunk_index: int
  start_sec: float
  end_sec: float
  turns: List[types.SpeakerTurn]
  frame_probs: np.ndarray
  frame_dt: float
  num_speakers: int
  reclustered: bool = False


class StreamingDiarizer:
  """Chunk-by-chunk online diarizer backed by causal FlaxSegment + centroids.

  Supports microphone/stream ingestion via ``push_audio()``, ``stream()``, and
  ``flush()``, as well as drop-in batch simulation via ``__call__()`` for use
  inside ``DiarizersPipeline(profile="streaming")``.
  """

  accepts_waveform_array: bool = True

  def __init__(
      self,
      segmentation_model: Optional[Any] = (
          flaxsegment_backend.DEFAULT_FLAXSEGMENT_CAUSAL_MODEL
      ),
      encoder: Optional[Any] = None,
      encoder_name: str = configs.DEFAULT_ECAPA_MODEL,
      config: Optional[StreamingConfig] = None,
      device: str = "cpu",
  ):
    self.config = config or StreamingConfig()
    self.device = str(device)
    self.encoder_name = str(encoder_name)
    self.encoder = encoder
    if isinstance(segmentation_model, str):
      self.segmentation_model_spec: Optional[str] = segmentation_model
      self._seg_mod: Optional[Any] = None
    else:
      self.segmentation_model_spec = None
      self._seg_mod = segmentation_model

    # Streaming state initialized via reset()
    self._pending_audio: np.ndarray = np.zeros((0,), dtype=np.float32)
    self._context_audio: np.ndarray = np.zeros((0,), dtype=np.float32)
    self._processed_samples: int = 0
    self._chunk_index: int = 0
    self._centroids: List[np.ndarray] = []
    self._active_mask: List[bool] = []
    self._centroid_weights: List[float] = []
    self._history_embs: List[np.ndarray] = []
    self._history_weights: List[float] = []
    self._history_spk_ids: List[int] = []
    self._turns: List[types.SpeakerTurn] = []
    self.last_frame_probs: Optional[np.ndarray] = None
    self.last_raw_frame_probs: Optional[np.ndarray] = None
    self.last_frame_dt: float = 0.02
    self.last_duration_sec: float = 0.0

  def reset(self) -> None:
    """Resets ring buffers, speaker centroids, and accumulated turns."""
    self._pending_audio = np.zeros((0,), dtype=np.float32)
    self._context_audio = np.zeros((0,), dtype=np.float32)
    self._processed_samples = 0
    self._chunk_index = 0
    self._centroids = []
    self._active_mask = []
    self._centroid_weights = []
    self._history_embs = []
    self._history_weights = []
    self._history_spk_ids = []
    self._turns = []
    self.last_frame_probs = None
    self.last_raw_frame_probs = None
    self.last_duration_sec = 0.0

  @property
  def num_speakers(self) -> int:
    return sum(1 for active in self._active_mask if active)

  def _ensure_segmentation_model(self) -> Any:
    if self._seg_mod is not None:
      return self._seg_mod
    if not self.segmentation_model_spec:
      return None
    if flaxsegment_backend.is_flaxsegment_model_id(
        self.segmentation_model_spec
    ):
      self._seg_mod = flaxsegment_backend.FlaxSegmentModel.from_pretrained(
          self.segmentation_model_spec, device=self.device
      )
    else:
      self._seg_mod = diarization.PyanNetSegmentation.from_pretrained(
          self.segmentation_model_spec, device=self.device
      )
    return self._seg_mod

  def _ensure_encoder(self) -> Any:
    if self.encoder is not None:
      return self.encoder
    if flaxspeaker_encoder.is_flaxspeaker_model_id(self.encoder_name):
      self.encoder = (
          flaxspeaker_encoder.FlaxSpeakerERes2Conformer.from_pretrained(
              self.encoder_name, device=self.device
          )
      )
    else:
      self.encoder = diarization.SpeechBrainECAPATDNN.from_pretrained(
          self.encoder_name, device=self.device
      )
    return self.encoder

  def _run_seg_window(
      self, context_wav: np.ndarray
  ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Runs causal segmentation -> ``(cls_argmax, ml_soft, frame_dt)``."""
    seg_mod = self._ensure_segmentation_model()
    sr = self.config.sample_rate
    if seg_mod is None:
      # Energy-VAD fallback when no neural segmentation model is provided.
      hop = max(1, int(round(0.02 * sr)))
      n_f = max(1, int(math.ceil(len(context_wav) / float(hop))))
      ml = np.zeros((n_f, 3), dtype=np.float32)
      cls_arg = np.zeros((n_f,), dtype=np.uint8)
      for fi in range(n_f):
        seg = context_wav[fi * hop:(fi + 1) * hop]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
        if rms > 1e-3:
          ml[fi, 0] = 1.0
          cls_arg[fi] = 1
      return cls_arg, ml, 0.02

    arr = np.asarray(context_wav, dtype=np.float32)[None, :]
    if getattr(seg_mod, "is_onnx_runner", False) or torch is None:
      lp = seg_mod(arr)
      if isinstance(lp, tuple):
        lp = lp[0]
      lp_np = np.asarray(lp, dtype=np.float32)
      cls_arg = np.argmax(lp_np[0], axis=-1).astype(np.uint8)
      ml = flaxsegment_backend.powerset_log_probs_to_multilabel_np(
          lp_np[0], soft=True
      )
    else:
      with torch.no_grad():
        inp = torch.from_numpy(arr).to(self.device)
        lp = seg_mod(inp)
        if isinstance(lp, tuple):
          lp = lp[0]
        cls_arg = torch.argmax(lp[0], dim=-1).cpu().numpy().astype(np.uint8)
        if hasattr(seg_mod, "to_multilabel"):
          ml = seg_mod.to_multilabel(lp, soft=True)[0].cpu().numpy()
        else:
          ml = flaxsegment_backend.powerset_log_probs_to_multilabel_np(
              lp[0].cpu().numpy(), soft=True
          )

    n_f = max(1, len(cls_arg))
    dur_s = max(1e-4, float(len(context_wav)) / float(sr))
    frame_dt = dur_s / float(n_f)
    return cls_arg, ml.astype(np.float32), frame_dt

  def _encode_segment(self, seg_wav: np.ndarray) -> np.ndarray:
    """Extracts a single L2-normalized embedding from a clean audio track."""
    encoder = self._ensure_encoder()
    sr = self.config.sample_rate
    is_fs = bool(getattr(encoder, "is_flaxspeaker_encoder", False))
    if is_fs:
      fb = flaxspeaker_encoder.compute_flaxspeaker_log_mel(
          seg_wav, sample_rate=sr, apply_agc=True, apply_cmvn=True
      )
    else:
      fb_raw = diarization.compute_log_mel_fbank(
          seg_wav, sample_rate=sr, apply_cmvn=True
      )
      fb = (
          fb_raw.numpy()
          if hasattr(fb_raw, "numpy")
          else np.asarray(fb_raw, dtype=np.float32)
      )
    if fb.shape[0] < 10:
      fb = np.pad(fb, ((0, 10 - fb.shape[0]), (0, 0)), mode="edge")
    fb = np.asarray(fb, dtype=np.float32)

    is_torch_mod = torch is not None and isinstance(encoder, torch.nn.Module)
    if is_torch_mod:
      with torch.no_grad():
        x_t = torch.from_numpy(fb).unsqueeze(0).to(self.device)
        if is_fs:
          m_t = torch.ones((1, fb.shape[0]), device=self.device)
          raw = encoder(x_t, mask=m_t)
        else:
          raw = encoder(x_t)
        if isinstance(raw, torch.Tensor):
          emb = F.normalize(raw, p=2, dim=-1).cpu().numpy()[0]
        else:
          emb = spectral.l2_normalize_rows(
              np.asarray(raw, dtype=np.float32).reshape(1, -1)
          )[0]
    else:
      raw = encoder(fb[None, :, :])
      emb = spectral.l2_normalize_rows(
          np.asarray(raw, dtype=np.float32).reshape(1, -1)
      )[0]
    return emb.astype(np.float32)

  def _assign_online_speakers(
      self,
      local_embs: Dict[int, Tuple[np.ndarray, float]],
      fixed_max_speakers: Optional[int] = None,
  ) -> Dict[int, int]:
    """Assigns local speaker slots (0..2) to global speaker IDs (0..K-1)."""
    if not local_embs:
      return {}
    max_k = (
        int(fixed_max_speakers)
        if fixed_max_speakers is not None
        else int(self.config.max_speakers)
    )
    max_k = max(1, max_k)
    local_slots = sorted(local_embs.keys())
    mapping: Dict[int, int] = {}

    active_gids = [
        i for i, active in enumerate(self._active_mask) if active
    ]
    if not active_gids:
      for sl in local_slots:
        emb, dur = local_embs[sl]
        if len(active_gids) < max_k:
          gid = len(self._centroids)
          self._centroids.append(emb.copy())
          self._active_mask.append(True)
          self._centroid_weights.append(dur)
          active_gids.append(gid)
        else:
          gid = active_gids[0]
        mapping[sl] = gid
        self._record_history(emb, dur, gid)
      return mapping

    # Score all local embeddings against active centroids via Hungarian match
    c_mat = np.stack([self._centroids[g] for g in active_gids], axis=0)
    l_mat = np.stack([local_embs[sl][0] for sl in local_slots], axis=0)
    sim = l_mat @ c_mat.T  # (L, K_active)
    n_l, n_k = sim.shape

    assigned_gids = set()
    if n_l <= n_k:
      ri, ci = optimize.linear_sum_assignment(sim, maximize=True)
      pairs = [(local_slots[int(r)], active_gids[int(c)], float(sim[r, c]))
               for r, c in zip(ri, ci)]
    else:
      pairs = []
      for r_i, sl in enumerate(local_slots):
        best_c = int(np.argmax(sim[r_i]))
        pairs.append((sl, active_gids[best_c], float(sim[r_i, best_c])))

    def _alloc_slot(emb_vec: np.ndarray, dur_val: float) -> Optional[int]:
      """Allocates an inactive slot or appends, strictly capped at max_k."""
      for idx_s, active in enumerate(self._active_mask):
        if not active and idx_s < max_k:
          self._centroids[idx_s] = emb_vec.copy()
          self._active_mask[idx_s] = True
          self._centroid_weights[idx_s] = dur_val
          return idx_s
      if len(self._centroids) < max_k:
        gid_new = len(self._centroids)
        self._centroids.append(emb_vec.copy())
        self._active_mask.append(True)
        self._centroid_weights.append(dur_val)
        return gid_new
      return None

    for sl, cand_gid, score in pairs:
      emb, dur = local_embs[sl]
      n_active = sum(1 for a in self._active_mask if a)
      can_spawn = (
          dur >= float(self.config.min_spawn_sec)
          and n_active < max_k
      )
      if score < self.config.cosine_threshold and can_spawn:
        new_gid = _alloc_slot(emb, dur)
        if new_gid is None:
          new_gid = cand_gid
        mapping[sl] = new_gid
        assigned_gids.add(new_gid)
        self._record_history(emb, dur, new_gid)
      else:
        gid = cand_gid
        if gid in assigned_gids and can_spawn:
          alt_gid = _alloc_slot(emb, dur)
          if alt_gid is not None:
            gid = alt_gid
        if gid not in assigned_gids or gid == cand_gid:
          # EMA centroid update only on confident matches to avoid drift
          if score >= 0.5 * self.config.cosine_threshold:
            ema = max(0.01, min(0.95, float(self.config.centroid_ema)))
            updated = (1.0 - ema) * self._centroids[gid] + ema * emb
            nrm = max(1e-12, float(np.linalg.norm(updated)))
            self._centroids[gid] = (updated / nrm).astype(np.float32)
            self._centroid_weights[gid] += dur
        mapping[sl] = gid
        assigned_gids.add(gid)
        self._record_history(emb, dur, gid)
    return mapping

  def _record_history(
      self, emb: np.ndarray, dur: float, gid: int
  ) -> None:
    self._history_embs.append(emb.copy())
    self._history_weights.append(float(dur))
    self._history_spk_ids.append(int(gid))
    max_h = max(8, int(self.config.max_history_embeddings))
    if len(self._history_embs) > max_h:
      self._history_embs = self._history_embs[-max_h:]
      self._history_weights = self._history_weights[-max_h:]
      self._history_spk_ids = self._history_spk_ids[-max_h:]

  def _maybe_recluster(
      self, fixed_num_speakers: Optional[int] = None
  ) -> bool:
    """Periodic global re-clustering with Hungarian speaker-ID preservation."""
    interval = int(self.config.recluster_interval_chunks)
    if interval <= 0 or self._chunk_index == 0:
      return False
    if self._chunk_index % interval != 0:
      return False
    if len(self._history_embs) < 4 or not self._centroids:
      return False

    embs = np.stack(self._history_embs, axis=0)
    weights = np.asarray(self._history_weights, dtype=np.float32)
    total_w = float(np.sum(weights))
    min_w = min(float(self.config.min_cluster_weight), 0.15 * total_w)
    labels = spectral.ward_cluster_auto_k(
        embs,
        min_clusters=self.config.min_speakers,
        max_clusters=self.config.max_speakers,
        merge_threshold=self.config.ward_merge_threshold,
        min_cluster_weight=min_w,
        weights=weights,
        num_clusters=fixed_num_speakers,
    )
    new_cents, _ = spectral.compute_weighted_centroids(
        embs, labels, weights=weights
    )
    if new_cents.shape[0] == 0:
      return False

    active_gids = [
        i for i, active in enumerate(self._active_mask) if active
    ]
    if not active_gids:
      active_gids = list(range(len(self._centroids)))
    old_mat = np.stack([self._centroids[g] for g in active_gids], axis=0)
    sim = new_cents @ old_mat.T  # (K_new, K_old)
    ri, ci = optimize.linear_sum_assignment(sim, maximize=True)

    # Retire over-spawned duplicate centroids while keeping surviving speaker
    # IDs stable via Hungarian assignment!
    new_active = [False] * len(self._centroids)
    matched_new = set()
    for r_i, c_i in zip(ri, ci):
      gid = active_gids[int(c_i)]
      self._centroids[gid] = new_cents[int(r_i)]
      new_active[gid] = True
      matched_new.add(int(r_i))
    for r_i in range(new_cents.shape[0]):
      if r_i not in matched_new and sum(new_active) < self.config.max_speakers:
        placed = False
        for idx_s, act in enumerate(new_active):
          if not act and idx_s < self.config.max_speakers:
            self._centroids[idx_s] = new_cents[r_i]
            new_active[idx_s] = True
            self._centroid_weights[idx_s] = 1.0
            placed = True
            break
        if not placed and len(self._centroids) < self.config.max_speakers:
          self._centroids.append(new_cents[r_i])
          new_active.append(True)
          self._centroid_weights.append(1.0)
    self._active_mask = new_active
    return True

  def process_chunk(
      self,
      audio_chunk: np.ndarray,
      num_speakers: Optional[int] = None,
  ) -> StreamingChunkResult:
    """Processes one audio chunk causally and returns incremental turns."""
    sr = self.config.sample_rate
    chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
    chunk_len = int(len(chunk))
    start_sec = float(self._processed_samples) / float(sr)
    end_sec = float(self._processed_samples + chunk_len) / float(sr)
    self._processed_samples += chunk_len
    self.last_duration_sec = end_sec

    if chunk_len == 0:
      return StreamingChunkResult(
          chunk_index=self._chunk_index,
          start_sec=start_sec,
          end_sec=end_sec,
          turns=[],
          frame_probs=np.zeros((0, max(1, len(self._centroids))), np.float32),
          frame_dt=self.last_frame_dt,
          num_speakers=self.num_speakers,
          reclustered=False,
      )

    # Update sliding context window (strictly past + current chunk)
    max_ctx_samp = max(
        chunk_len, int(round(self.config.context_duration_sec * sr))
    )
    if self._context_audio.size == 0:
      self._context_audio = chunk.copy()
    else:
      self._context_audio = np.concatenate([self._context_audio, chunk])
      if len(self._context_audio) > max_ctx_samp:
        self._context_audio = self._context_audio[-max_ctx_samp:]

    cls_arg, ml_soft, frame_dt = self._run_seg_window(self._context_audio)
    self.last_frame_dt = frame_dt

    # Extract only frames belonging to the newly arrived chunk at the tail.
    chunk_dur = float(chunk_len) / float(sr)
    n_chunk_frames = max(1, min(len(cls_arg), int(round(chunk_dur / frame_dt))))
    tail_cls = cls_arg[-n_chunk_frames:]
    tail_ml = ml_soft[-n_chunk_frames:]

    # Extract clean single-speaker tracks inside this chunk, optionally
    # borrowing contiguous same-slot causal past frames up to target_embed_sec
    # (zero future lookahead) for higher-SNR short-chunk speaker embeddings.
    local_embs: Dict[int, Tuple[np.ndarray, float]] = {}
    min_f = max(
        1, int(round(self.config.min_embed_sec / max(1e-6, frame_dt)))
    )
    target_f = max(
        min_f,
        int(round(self.config.target_embed_sec / max(1e-6, frame_dt))),
    )
    samp_per_f = max(1, int(round(frame_dt * sr)))
    ctx_len = int(len(self._context_audio))
    tail_offset_f = len(cls_arg) - n_chunk_frames
    for sl in (0, 1, 2):
      clean_idx = np.where(tail_cls == (sl + 1))[0]
      used_soft = False
      if len(clean_idx) < min_f:
        clean_idx = np.where(tail_ml[:, sl] >= self.config.min_active_prob)[0]
        used_soft = True
      if len(clean_idx) < min_f:
        continue

      # Gather global context indices for this chunk's active frames
      ctx_indices = [tail_offset_f + int(fi) for fi in clean_idx]
      # If chunk track is shorter than target_embed_sec, walk backward
      # contiguously inside strictly past context for the same local slot
      # (stopping on any >=0.25s silence/turn gap).
      if len(ctx_indices) < target_f and ctx_indices[0] > 0:
        max_gap_f = max(1, int(round(0.25 / max(1e-6, frame_dt))))
        borrowed: List[int] = []
        gap = 0
        f_cur = ctx_indices[0] - 1
        while f_cur >= 0 and (len(ctx_indices) + len(borrowed)) < target_f:
          is_same = (
              (ml_soft[f_cur, sl] >= self.config.min_active_prob)
              if used_soft
              else (int(cls_arg[f_cur]) == (sl + 1))
          )
          if is_same:
            borrowed.append(f_cur)
            gap = 0
          else:
            gap += 1
            if gap > max_gap_f:
              break
          f_cur -= 1
        if borrowed:
          borrowed.reverse()
          ctx_indices = borrowed + ctx_indices

      pieces = [
          self._context_audio[
              min(ctx_len, int(fi) * samp_per_f):
              min(ctx_len, (int(fi) + 1) * samp_per_f)
          ]
          for fi in ctx_indices
      ]
      seg_wav = (
          np.concatenate([p for p in pieces if p.size > 0])
          if pieces
          else np.zeros((0,), dtype=np.float32)
      )
      if seg_wav.size >= int(0.1 * sr):
        emb = self._encode_segment(seg_wav)
        # Store effective clean audio duration (including contiguous causal
        # context up to target_embed_sec) so spawn confidence reflects real SNR.
        eff_dur = float(len(ctx_indices)) * frame_dt
        local_embs[sl] = (emb, eff_dur)

    max_k = num_speakers if num_speakers is not None else None
    local_to_global = self._assign_online_speakers(
        local_embs, fixed_max_speakers=max_k
    )
    n_k = max(1, len(self._centroids))
    chunk_probs = np.zeros((n_chunk_frames, n_k), dtype=np.float32)
    for sl, gid in local_to_global.items():
      if 0 <= gid < n_k:
        chunk_probs[:, gid] = np.maximum(chunk_probs[:, gid], tail_ml[:, sl])

    # Fallback assignment for short active blips without extracted embedding
    if not local_to_global and self.num_speakers > 0:
      max_act = np.max(tail_ml, axis=1)
      if float(np.max(max_act)) >= self.config.min_active_prob:
        active_gids = [
            i for i, active in enumerate(self._active_mask) if active
        ]
        last_gid = (
            self._history_spk_ids[-1]
            if self._history_spk_ids
            else active_gids[0]
        )
        if last_gid not in active_gids:
          last_gid = active_gids[0]
        chunk_probs[:, min(last_gid, n_k - 1)] = max_act

    raw_turns = diarization.probs_to_rttm_turns(
        chunk_probs,
        frame_dt=frame_dt,
        duration_sec=chunk_dur,
        primary_threshold=self.config.min_active_prob,
        overlap_threshold=self.config.overlap_threshold,
        min_duration_on=0.05,
        min_duration_off=0.10,
        allow_overlap=self.config.allow_overlap,
    )
    chunk_turns = [
        types.SpeakerTurn(
            start=start_sec + t.start,
            end=min(end_sec, start_sec + t.end),
            speaker=t.speaker,
        )
        for t in raw_turns
        if (start_sec + t.end) > (start_sec + t.start)
    ]

    for ct in chunk_turns:
      if (
          self._turns
          and self._turns[-1].speaker == ct.speaker
          and abs(ct.start - self._turns[-1].end) <= 0.15
      ):
        self._turns[-1].end = max(self._turns[-1].end, ct.end)
      else:
        self._turns.append(ct)

    self._chunk_index += 1
    reclustered = self._maybe_recluster(fixed_num_speakers=num_speakers)

    return StreamingChunkResult(
        chunk_index=self._chunk_index - 1,
        start_sec=start_sec,
        end_sec=end_sec,
        turns=chunk_turns,
        frame_probs=chunk_probs,
        frame_dt=frame_dt,
        num_speakers=self.num_speakers,
        reclustered=reclustered,
    )

  def push_audio(
      self,
      audio_chunk: np.ndarray,
      num_speakers: Optional[int] = None,
  ) -> List[StreamingChunkResult]:
    """Buffers arbitrary-sized audio packets and emits fixed-size chunks."""
    arr = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
    if arr.size == 0:
      return []
    if self._pending_audio.size == 0:
      self._pending_audio = arr.copy()
    else:
      self._pending_audio = np.concatenate([self._pending_audio, arr])

    step_samp = max(
        1, int(round(self.config.chunk_duration_sec * self.config.sample_rate))
    )
    results: List[StreamingChunkResult] = []
    while len(self._pending_audio) >= step_samp:
      blk = self._pending_audio[:step_samp]
      self._pending_audio = self._pending_audio[step_samp:]
      results.append(self.process_chunk(blk, num_speakers=num_speakers))
    return results

  def flush(
      self, num_speakers: Optional[int] = None
  ) -> List[StreamingChunkResult]:
    """Processes any remaining buffered audio at end-of-stream."""
    if self._pending_audio.size == 0:
      return []
    tail = self._pending_audio
    self._pending_audio = np.zeros((0,), dtype=np.float32)
    return [self.process_chunk(tail, num_speakers=num_speakers)]

  def stream(
      self,
      audio_iter: Iterable[np.ndarray],
      num_speakers: Optional[int] = None,
  ) -> Iterator[StreamingChunkResult]:
    """Generator yielding incremental results over an iterable of audio."""
    for pkt in audio_iter:
      for res in self.push_audio(pkt, num_speakers=num_speakers):
        yield res
    for res in self.flush(num_speakers=num_speakers):
      yield res

  def get_all_turns(self) -> List[types.SpeakerTurn]:
    """Returns a copy of all speaker turns accumulated in the current stream."""
    return [
        types.SpeakerTurn(start=t.start, end=t.end, speaker=t.speaker)
        for t in self._turns
    ]

  def __call__(
      self,
      audio_input: Union[str, np.ndarray, Tuple[np.ndarray, int]],
      num_speakers: Optional[int] = None,
  ) -> List[types.SpeakerTurn]:
    """Simulates online streaming diarization over a full recording."""
    self.reset()
    wav = diarization.load_audio_16k(
        audio_input, target_sr=self.config.sample_rate
    )
    if wav.size == 0:
      return []
    step_samp = max(
        1, int(round(self.config.chunk_duration_sec * self.config.sample_rate))
    )
    chunks = [
        wav[s:s + step_samp] for s in range(0, len(wav), step_samp)
    ]
    prob_blocks: List[np.ndarray] = []
    for res in self.stream(chunks, num_speakers=num_speakers):
      if res.frame_probs.size > 0:
        prob_blocks.append(res.frame_probs)

    if prob_blocks:
      max_k = max(b.shape[1] for b in prob_blocks)
      padded = [
          np.pad(b, ((0, 0), (0, max_k - b.shape[1])))
          if b.shape[1] < max_k
          else b
          for b in prob_blocks
      ]
      full_p = np.concatenate(padded, axis=0).astype(np.float32)
      self.last_raw_frame_probs = full_p
      self.last_frame_probs = full_p
    return self.get_all_turns()
