"""Apache-2.0 standalone PyTorch & ONNX backend for FlaxSegment models.

Loads pretrained ``FlaxSegment`` speaker segmentation checkpoints
(``config.json`` + ``model.safetensors`` or ``model.onnx``) with zero JAX
dependency and zero Hugging Face authentication token required.

Contract (shared across all FlaxSegment architectures):
  - Sample rate: 16 kHz mono float32 waveforms ``(B, T_wav)``
  - Output frame rate: 50 Hz (exact ``500`` frames per ``10.0s`` chunk)
  - Powerset output: ``(B, T, 7)`` log-probabilities over 7 speaker states
    (silence, spk0, spk1, spk2, spk0+1, spk0+2, spk1+2)
  - Auxiliary SCD output: ``(B, T)`` frame-level speaker-change logits
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
  import torch
  import torch.nn as nn
  import torch.nn.functional as F
except ImportError:  # pragma: no cover
  torch = None  # type: ignore
  nn = None  # type: ignore
  F = None  # type: ignore

from diarizers import flaxspeaker_encoder


FLAXSEGMENT_ARCHITECTURES = (
    "sincnet_bilstm",
    "fbank_conformer_small",
    "fbank_conformer_base",
    "fbank_conformer_causal",
    "eres2_conformer_seg",
)

DEFAULT_FLAXSEGMENT_MODEL = (
    "diarizers-community/flaxsegment-fbank-conformer-base"
)
DEFAULT_FLAXSEGMENT_SMALL_MODEL = (
    "diarizers-community/flaxsegment-fbank-conformer-small"
)
DEFAULT_FLAXSEGMENT_CAUSAL_MODEL = (
    "diarizers-community/flaxsegment-fbank-conformer-causal"
)

_POWERSET_MAPPING_NP = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)


def is_flaxsegment_model_id(name: Optional[str]) -> bool:
  """Returns True when ``name`` refers to a FlaxSegment model or ONNX file."""
  if not name or not isinstance(name, str):
    return False
  low = name.strip().lower()
  if not low:
    return False
  if low.endswith(".onnx"):
    return True
  if "flaxsegment" in low or "flax_segment" in low or "flax-segment" in low:
    return True
  for arch in FLAXSEGMENT_ARCHITECTURES:
    if arch in low:
      return True
  if os.path.isdir(name):
    cfg_path = os.path.join(name, "config.json")
    if os.path.isfile(cfg_path):
      try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
          cfg = json.load(fh)
        if cfg.get("model_type") == "flaxsegment":
          return True
        if cfg.get("architecture") in FLAXSEGMENT_ARCHITECTURES:
          return True
      except Exception:
        return False
    if os.path.isfile(os.path.join(name, "model.onnx")):
      return True
  return False


def powerset_log_probs_to_multilabel_np(
    log_probs: np.ndarray,
    soft: bool = True,
) -> np.ndarray:
  """Converts ``(..., 7)`` powerset log-probs to ``(..., 3)`` speaker probs."""
  lp = np.asarray(log_probs, dtype=np.float32)
  if soft:
    probs = np.exp(np.clip(lp, -40.0, 0.0))
  else:
    idx = np.argmax(lp, axis=-1)
    probs = np.eye(lp.shape[-1], dtype=np.float32)[idx]
  return np.matmul(probs, _POWERSET_MAPPING_NP).astype(np.float32)


def scd_logits_to_probs_np(scd_logits: np.ndarray) -> np.ndarray:
  """Applies numerically stable sigmoid to ``scd_logits``."""
  x = np.clip(np.asarray(scd_logits, dtype=np.float32), -40.0, 40.0)
  return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def detect_scd_peaks(
    scd_probs: np.ndarray,
    frame_dt: float = 0.02,
    threshold: float = 0.5,
    min_distance_sec: float = 0.5,
) -> List[Tuple[float, float]]:
  """Extracts local speaker-change peaks ``(time_sec, confidence)``."""
  probs = np.asarray(scd_probs, dtype=np.float32).reshape(-1)
  if probs.size == 0:
    return []
  min_dist = max(1, int(round(float(min_distance_sec) / max(1e-6, frame_dt))))
  cand: List[Tuple[int, float]] = []
  n = len(probs)
  for i in range(n):
    v = float(probs[i])
    if v < threshold:
      continue
    left_ok = i == 0 or v >= float(probs[i - 1])
    right_ok = i == n - 1 or v > float(probs[i + 1])
    strict_local = (
        n == 1
        or (i > 0 and v > float(probs[i - 1]))
        or (i < n - 1 and v > float(probs[i + 1]))
    )
    if left_ok and right_ok and strict_local:
      cand.append((i, v))
  # Greedy non-maximum suppression by descending confidence.
  cand.sort(key=lambda item: (-item[1], item[0]))
  selected: List[Tuple[int, float]] = []
  for idx, conf in cand:
    if all(abs(idx - s_idx) >= min_dist for s_idx, _ in selected):
      selected.append((idx, conf))
  selected.sort(key=lambda item: item[0])
  return [(float(idx) * float(frame_dt), float(conf)) for idx, conf in selected]


@dataclasses.dataclass
class FlaxSegmentConfig:
  """Architecture & frontend configuration for a FlaxSegment model."""

  model_type: str = "flaxsegment"
  architecture: str = "fbank_conformer_base"
  num_classes: int = 7
  sample_rate: int = 16000
  frame_rate_hz: float = 50.0
  chunk_duration_sec: float = 10.0
  n_mels: int = 80
  n_fft: int = 512
  win_length: int = 400
  hop_length: int = 160
  fmin: float = 20.0
  fmax: float = 7600.0
  d_model: int = 256
  num_layers: int = 6
  num_heads: int = 4
  ffn_mult: int = 4
  conv_kernel_size: int = 15
  lstm_hidden: int = 128
  lstm_layers: int = 4
  stem_channels: int = 32
  causal: bool = False
  right_context_frames: int = 0
  has_scd_head: bool = True
  apply_cmvn: bool = True

  @property
  def frame_dt(self) -> float:
    return 1.0 / max(1.0, float(self.frame_rate_hz))

  @property
  def frames_per_chunk(self) -> int:
    return int(
        round(float(self.chunk_duration_sec) * float(self.frame_rate_hz))
    )

  def to_dict(self) -> Dict[str, Any]:
    return dataclasses.asdict(self)

  @classmethod
  def for_architecture(
      cls, architecture: str, **overrides: Any
  ) -> "FlaxSegmentConfig":
    """Builds canonical preset hyperparameters for a FlaxSegment backbone."""
    arch = str(architecture).strip().lower()
    if arch not in FLAXSEGMENT_ARCHITECTURES:
      raise ValueError(
          f"Unknown FlaxSegment architecture '{architecture}'. "
          f"Choose one of: {', '.join(FLAXSEGMENT_ARCHITECTURES)}."
      )
    presets: Dict[str, Dict[str, Any]] = {
        "sincnet_bilstm": {
            "architecture": "sincnet_bilstm",
            "d_model": 128,
            "lstm_hidden": 128,
            "lstm_layers": 4,
            "causal": False,
            "apply_cmvn": False,
        },
        "fbank_conformer_small": {
            "architecture": "fbank_conformer_small",
            "d_model": 144,
            "num_layers": 4,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "stem_channels": 32,
            "causal": False,
            "apply_cmvn": True,
        },
        "fbank_conformer_base": {
            "architecture": "fbank_conformer_base",
            "d_model": 256,
            "num_layers": 6,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "stem_channels": 32,
            "causal": False,
            "apply_cmvn": True,
        },
        "fbank_conformer_causal": {
            "architecture": "fbank_conformer_causal",
            "d_model": 192,
            "num_layers": 6,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "stem_channels": 32,
            "causal": True,
            "right_context_frames": 0,
            "apply_cmvn": False,
        },
        "eres2_conformer_seg": {
            "architecture": "eres2_conformer_seg",
            "d_model": 256,
            "num_layers": 4,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "stem_channels": 32,
            "causal": False,
            "apply_cmvn": True,
        },
    }
    params = dict(presets[arch])
    params.update(overrides)
    return cls(**params)

  @classmethod
  def from_dict(cls, raw: Dict[str, Any]) -> "FlaxSegmentConfig":
    arch = str(raw.get("architecture", "fbank_conformer_base"))
    if arch in FLAXSEGMENT_ARCHITECTURES:
      base = cls.for_architecture(arch).to_dict()
    else:
      base = cls().to_dict()
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    for k, v in raw.items():
      if k in valid_fields:
        base[k] = v
    return cls(**base)


def compute_flaxsegment_log_mel(
    waveforms: Any,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    causal: bool = False,
    apply_cmvn: bool = True,
    log_offset: float = 1e-6,
) -> Any:
  """Computes exact 100 Hz ``(B, T_mel, n_mels)`` log-mel features.

  When ``causal=True``, uses strictly left-only window padding (``win - hop``
  samples on the left, ``0`` on the right) and disables future-leaking global
  utterance CMVN so frame ``t`` depends only on samples ``< (t + 1) * hop``.
  For a 10.0s 16 kHz chunk (160,000 samples), returns exact ``T_mel = 1000``.
  """
  is_torch = torch is not None and isinstance(waveforms, torch.Tensor)
  mel_basis = flaxspeaker_encoder.build_slaney_mel_filterbank(
      sample_rate=sample_rate,
      n_fft=n_fft,
      n_mels=n_mels,
      fmin=fmin,
      fmax=fmax,
  )
  if is_torch:
    wav = waveforms.float()
    if wav.ndim == 1:
      wav = wav.unsqueeze(0)
    elif wav.ndim == 3 and wav.shape[1] == 1:
      wav = wav.squeeze(1)
    bsz, n_samp = wav.shape
    t_target = max(1, (n_samp + hop_length - 1) // hop_length)
    need_len = (t_target - 1) * hop_length + win_length
    if causal:
      left_pad = max(0, win_length - hop_length)
      right_pad = max(0, need_len - (n_samp + left_pad))
    else:
      total_pad = max(0, need_len - n_samp)
      left_pad = total_pad // 2
      right_pad = total_pad - left_pad
    padded = F.pad(wav, (left_pad, right_pad), mode="constant", value=0.0)
    win_t = torch.hann_window(
        win_length, periodic=True, dtype=wav.dtype, device=wav.device
    )
    stft = torch.stft(
        padded,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win_t,
        center=False,
        return_complex=True,
    )
    power = stft.real.pow(2) + stft.imag.pow(2)  # (B, n_freqs, T)
    mel_t = torch.from_numpy(mel_basis).to(device=wav.device, dtype=wav.dtype)
    feats = torch.einsum("mf,bft->btm", mel_t, power)
    feats = torch.log(feats.clamp(min=0.0) + float(log_offset))
    if feats.shape[1] > t_target:
      feats = feats[:, :t_target, :]
    elif feats.shape[1] < t_target:
      feats = F.pad(feats, (0, 0, 0, t_target - feats.shape[1]))
    if apply_cmvn and not causal and feats.shape[1] > 0:
      feats = feats - feats.mean(dim=1, keepdim=True)
    return feats

  arr = np.asarray(waveforms, dtype=np.float32)
  if arr.ndim == 1:
    arr = arr[None, :]
  elif arr.ndim == 3 and arr.shape[1] == 1:
    arr = arr[:, 0, :]
  bsz, n_samp = arr.shape
  t_target = max(1, (n_samp + hop_length - 1) // hop_length)
  need_len = (t_target - 1) * hop_length + win_length
  if causal:
    left_pad = max(0, win_length - hop_length)
    right_pad = max(0, need_len - (n_samp + left_pad))
  else:
    total_pad = max(0, need_len - n_samp)
    left_pad = total_pad // 2
    right_pad = total_pad - left_pad
  padded = np.pad(arr, ((0, 0), (left_pad, right_pad)), mode="constant")
  win = np.hanning(win_length + 1)[:-1].astype(np.float32)
  idx = (
      np.arange(win_length)[None, :]
      + np.arange(t_target)[:, None] * hop_length
  )
  out = np.zeros((bsz, t_target, n_mels), dtype=np.float32)
  for b_i in range(bsz):
    frames = padded[b_i][idx] * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    f_b = np.log(np.maximum(power @ mel_basis.T, 0.0) + float(log_offset))
    if apply_cmvn and not causal and f_b.shape[0] > 0:
      f_b = f_b - np.mean(f_b, axis=0, keepdims=True)
    out[b_i] = f_b
  return out


def _read_safetensors_np(path: str) -> Dict[str, np.ndarray]:
  """Reads a safetensors file to numpy arrays without requiring PyTorch."""
  from safetensors.numpy import load_file as st_load

  return st_load(path)


if nn is not None:

  def _apply_rope_4d(x: torch.Tensor) -> torch.Tensor:
    """Applies Rotary Position Embedding to ``(B, T, H, D_h)``."""
    seq_len = x.shape[1]
    head_dim = x.shape[-1]
    half = head_dim // 2
    if half <= 0:
      return x
    inv_freq = 1.0 / (
        10000.0
        ** (
            torch.arange(0, half, device=x.device, dtype=torch.float32)
            / float(half)
        )
    )
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos_a = torch.cos(angles)[None, :, None, :].to(x.dtype)
    sin_a = torch.sin(angles)[None, :, None, :].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:2 * half]
    rot = torch.cat(
        [x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], dim=-1
    )
    if 2 * half < head_dim:
      rot = torch.cat([rot, x[..., 2 * half:]], dim=-1)
    return rot

  class _FlaxSegConformerBlock(nn.Module):
    """RoPE Conformer block supporting both bidirectional and causal modes."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        ffn_mult: int = 4,
        conv_kernel_size: int = 15,
        causal: bool = False,
        right_context_frames: int = 0,
    ):
      super().__init__()
      self.d_model = d_model
      self.num_heads = num_heads
      self.head_dim = max(2, d_model // num_heads)
      self.inner_dim = self.num_heads * self.head_dim
      self.conv_kernel_size = int(conv_kernel_size)
      self.causal = bool(causal)
      self.right_context_frames = max(0, int(right_context_frames))
      ffn_dim = max(d_model, int(d_model * ffn_mult))

      self.ffn1_norm = nn.LayerNorm(d_model)
      self.ffn1_up = nn.Linear(d_model, ffn_dim)
      self.ffn1_down = nn.Linear(ffn_dim, d_model)

      self.attn_norm = nn.LayerNorm(d_model)
      self.qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
      self.attn_out = nn.Linear(self.inner_dim, d_model)

      self.conv_norm = nn.LayerNorm(d_model)
      self.conv_pw1 = nn.Linear(d_model, 2 * d_model)
      self.conv_dw = nn.Conv1d(
          d_model,
          d_model,
          kernel_size=self.conv_kernel_size,
          padding=0,
          groups=d_model,
          bias=False,
      )
      self.conv_post_norm = nn.LayerNorm(d_model)
      self.conv_pw2 = nn.Linear(d_model, d_model)

      self.ffn2_norm = nn.LayerNorm(d_model)
      self.ffn2_up = nn.Linear(d_model, ffn_dim)
      self.ffn2_down = nn.Linear(ffn_dim, d_model)
      self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      bsz, seq_len, _ = x.shape

      # Macaron FFN 1
      x = x + 0.5 * self.ffn1_down(F.silu(self.ffn1_up(self.ffn1_norm(x))))

      # RoPE Multi-Head Self-Attention (strictly causal when self.causal=True)
      qkv = self.qkv(self.attn_norm(x))
      q, k, v = torch.chunk(qkv, 3, dim=-1)
      q = _apply_rope_4d(q.view(bsz, seq_len, self.num_heads, self.head_dim))
      k = _apply_rope_4d(k.view(bsz, seq_len, self.num_heads, self.head_dim))
      v = v.view(bsz, seq_len, self.num_heads, self.head_dim)
      scale = 1.0 / math.sqrt(float(self.head_dim))
      scores = (
          torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 3, 1)) * scale
      )
      if self.causal:
        idx = torch.arange(seq_len, device=x.device)
        # Allow attending to j <= i + right_context_frames
        future_mask = idx[None, :] > (idx[:, None] + self.right_context_frames)
        scores = scores.masked_fill(future_mask[None, None, :, :], -1e9)
      attn_w = torch.softmax(scores, dim=-1)
      ctx = torch.matmul(attn_w, v.permute(0, 2, 1, 3))
      ctx = ctx.permute(0, 2, 1, 3).reshape(bsz, seq_len, self.inner_dim)
      x = x + self.attn_out(ctx)

      # Depthwise Separable Convolution Module (causal left-pad if causal)
      h_a, h_b = torch.chunk(self.conv_pw1(self.conv_norm(x)), 2, dim=-1)
      h_c = (h_a * torch.sigmoid(h_b)).transpose(1, 2)  # (B, D, T)
      if self.causal:
        h_c = F.pad(h_c, (self.conv_kernel_size - 1, 0))
      else:
        pad_l = (self.conv_kernel_size - 1) // 2
        pad_r = (self.conv_kernel_size - 1) - pad_l
        h_c = F.pad(h_c, (pad_l, pad_r))
      h_c = self.conv_dw(h_c).transpose(1, 2)
      h_c = self.conv_pw2(F.silu(self.conv_post_norm(h_c)))
      x = x + h_c

      # Macaron FFN 2 + Final LayerNorm
      x = x + 0.5 * self.ffn2_down(F.silu(self.ffn2_up(self.ffn2_norm(x))))
      return self.final_norm(x)

  class _FrameNorm2d(nn.Module):
    """Per-frame (C, F) normalization with zero cross-time leakage."""

    def __init__(self, channels: int, eps: float = 1e-5):
      super().__init__()
      self.eps = eps
      self.weight = nn.Parameter(torch.ones(channels))
      self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      # x: (B, C, T, F) -> normalize independently per (b, t) over (C, F)
      mean = x.mean(dim=(1, 3), keepdim=True)
      var = x.var(dim=(1, 3), unbiased=False, keepdim=True)
      y = (x - mean) * torch.rsqrt(var + self.eps)
      return y * self.weight[None, :, None, None] + self.bias[
          None, :, None, None
      ]

  class _Subsample2DStem(nn.Module):
    """2x temporal, 2x frequency Conv2d stem (exact 100 Hz -> 50 Hz)."""

    def __init__(
        self,
        n_mels: int = 80,
        stem_channels: int = 32,
        d_model: int = 256,
        causal: bool = False,
    ):
      super().__init__()
      self.causal = bool(causal)
      self.conv1 = nn.Conv2d(1, stem_channels, kernel_size=3, stride=(1, 1))
      self.norm1: nn.Module = (
          _FrameNorm2d(stem_channels)
          if self.causal
          else nn.GroupNorm(1, stem_channels)
      )
      self.conv2 = nn.Conv2d(
          stem_channels, stem_channels, kernel_size=3, stride=(2, 2)
      )
      self.norm2: nn.Module = (
          _FrameNorm2d(stem_channels)
          if self.causal
          else nn.GroupNorm(1, stem_channels)
      )
      out_freq = (n_mels + 2 - 3) // 2 + 1
      self.proj = nn.Linear(stem_channels * out_freq, d_model)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
      # feats: (B, T_mel, F) -> (B, 1, T_mel, F)
      h = feats.unsqueeze(1)
      if self.causal:
        # Left-only time padding (2, 0), symmetric freq padding (1, 1)
        h = F.pad(h, (1, 1, 2, 0))
      else:
        h = F.pad(h, (1, 1, 1, 1))
      h = F.silu(self.norm1(self.conv1(h)))
      if self.causal:
        # For T_mel=1000, left_pad=1, right_pad=0 -> T_out=500 covering
        # [2u-1, 2u, 2u+1] (no future mel frames beyond 20ms frame u).
        h = F.pad(h, (1, 1, 1, 0))
      else:
        h = F.pad(h, (1, 1, 1, 1))
      h = F.silu(self.norm2(self.conv2(h)))
      # (B, C, T_50, F_out) -> (B, T_50, C * F_out)
      bsz, ch, t_out, f_out = h.shape
      return self.proj(h.permute(0, 2, 3, 1).reshape(bsz, t_out, ch * f_out))

  class _ERes2SegBlock2D(nn.Module):
    """Lightweight multi-scale 2D Res2Net block for ``eres2_conformer_seg``."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int] = (1, 1),
        scale: int = 4,
    ):
      super().__init__()
      self.scale = max(2, int(scale))
      grp = max(4, out_ch // self.scale)
      inner = grp * self.scale
      self.grp = grp
      self.pw1 = nn.Conv2d(in_ch, inner, kernel_size=1, bias=False)
      self.bn1 = nn.GroupNorm(1, inner)
      self.convs = nn.ModuleList([
          nn.Conv2d(
              grp,
              grp,
              kernel_size=3,
              stride=stride,
              padding=1,
              bias=False,
          )
          for _ in range(self.scale)
      ])
      self.bns = nn.ModuleList(
          [nn.GroupNorm(1, grp) for _ in range(self.scale)]
      )
      self.pw2 = nn.Conv2d(inner, out_ch, kernel_size=1, bias=False)
      self.bn2 = nn.GroupNorm(1, out_ch)
      if stride != (1, 1) or in_ch != out_ch:
        self.skip = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, bias=False
            ),
            nn.GroupNorm(1, out_ch),
        )
      else:
        self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      res = x
      h = F.silu(self.bn1(self.pw1(x)))
      splits = torch.chunk(h, self.scale, dim=1)
      outs: List[torch.Tensor] = []
      prev: Optional[torch.Tensor] = None
      for idx, sp in enumerate(splits):
        y = F.silu(self.bns[idx](self.convs[idx](sp)))
        if prev is not None:
          y = y + prev
        outs.append(y)
        prev = y
      h = self.bn2(self.pw2(torch.cat(outs, dim=1)))
      if self.skip is not None:
        res = self.skip(res)
      return F.silu(h + res)

  class _SincNet50Hz(nn.Module):
    """50 Hz waveform SincNet frontend (320x downsampling = 500 frames/10s)."""

    def __init__(self, sample_rate: int = 16000):
      super().__init__()
      from diarizers import diarization as diar_lib

      self.wav_norm = nn.InstanceNorm1d(1, affine=True)
      self.sinc_fb = diar_lib.ParamSincFB(
          n_filters=80, kernel_size=251, stride=10, sample_rate=sample_rate
      )
      self.conv2 = nn.Conv1d(80, 60, kernel_size=5, padding=2)
      self.conv3 = nn.Conv1d(60, 60, kernel_size=5, padding=2)
      self.norm1 = nn.InstanceNorm1d(80, affine=True)
      self.norm2 = nn.InstanceNorm1d(60, affine=True)
      self.norm3 = nn.InstanceNorm1d(60, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      # x: (B, 1, T_wav); 160000 -> 16000 -> 4000 -> 1000 -> 500
      h = self.wav_norm(x)
      h = F.conv1d(h, self.sinc_fb.filters(), stride=10, padding=125)
      h = F.leaky_relu(self.norm1(F.max_pool1d(torch.abs(h), 4, stride=4)))
      h = F.leaky_relu(self.norm2(F.max_pool1d(self.conv2(h), 4, stride=4)))
      h = F.leaky_relu(self.norm3(F.max_pool1d(self.conv3(h), 2, stride=2)))
      return h.transpose(1, 2)  # (B, T_50, 60)

  class FlaxSegmentModel(nn.Module):
    """Pure-PyTorch FlaxSegment powerset + SCD speaker segmentation model.

    Supports all 5 Apache-2.0 architectures:
      - ``sincnet_bilstm``
      - ``fbank_conformer_small``
      - ``fbank_conformer_base``
      - ``fbank_conformer_causal``
      - ``eres2_conformer_seg``
    """

    is_flaxsegment_model: bool = True

    def __init__(self, config: Optional[FlaxSegmentConfig] = None):
      super().__init__()
      self.config = config or FlaxSegmentConfig()
      cfg = self.config
      self.architecture = cfg.architecture
      self.num_classes = int(cfg.num_classes)
      self.causal = bool(cfg.causal)
      self.frame_rate_hz = float(cfg.frame_rate_hz)

      if self.architecture == "sincnet_bilstm":
        self.sincnet = _SincNet50Hz(sample_rate=cfg.sample_rate)
        self.lstm = nn.LSTM(
            60,
            cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.mlp1 = nn.Linear(2 * cfg.lstm_hidden, cfg.d_model)
        self.mlp2 = nn.Linear(cfg.d_model, cfg.d_model)
        head_in = cfg.d_model
      elif self.architecture == "eres2_conformer_seg":
        c0 = cfg.stem_channels
        self.stem_conv = nn.Conv2d(
            1, c0, kernel_size=3, stride=(1, 2), padding=1, bias=False
        )
        self.stem_norm = nn.GroupNorm(1, c0)
        self.stage0 = _ERes2SegBlock2D(c0, c0 * 2, stride=(2, 2))
        self.stage1 = _ERes2SegBlock2D(c0 * 2, c0 * 4, stride=(1, 2))
        f_out = max(1, (cfg.n_mels + 7) // 8)
        self.in_proj = nn.Linear(c0 * 4 * f_out, cfg.d_model)
        self.blocks = nn.ModuleList([
            _FlaxSegConformerBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ffn_mult=cfg.ffn_mult,
                conv_kernel_size=cfg.conv_kernel_size,
                causal=cfg.causal,
                right_context_frames=cfg.right_context_frames,
            )
            for _ in range(cfg.num_layers)
        ])
        head_in = cfg.d_model
      else:
        # fbank_conformer_small / fbank_conformer_base / fbank_conformer_causal
        self.stem = _Subsample2DStem(
            n_mels=cfg.n_mels,
            stem_channels=cfg.stem_channels,
            d_model=cfg.d_model,
            causal=cfg.causal,
        )
        self.blocks = nn.ModuleList([
            _FlaxSegConformerBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ffn_mult=cfg.ffn_mult,
                conv_kernel_size=cfg.conv_kernel_size,
                causal=cfg.causal,
                right_context_frames=cfg.right_context_frames,
            )
            for _ in range(cfg.num_layers)
        ])
        head_in = cfg.d_model

      self.powerset_head = nn.Linear(head_in, self.num_classes)
      self.scd_head = (
          nn.Linear(head_in, 1) if cfg.has_scd_head else None
      )
      self.register_buffer(
          "powerset_mapping",
          torch.from_numpy(_POWERSET_MAPPING_NP.copy()),
          persistent=False,
      )

    def _encode_frames(self, waveforms: torch.Tensor) -> torch.Tensor:
      if waveforms.ndim == 1:
        waveforms = waveforms.unsqueeze(0)
      if self.architecture == "sincnet_bilstm":
        wav_3d = waveforms.unsqueeze(1) if waveforms.ndim == 2 else waveforms
        h = self.sincnet(wav_3d)
        h, _ = self.lstm(h)
        h = F.leaky_relu(self.mlp1(h))
        return F.leaky_relu(self.mlp2(h))

      cfg = self.config
      feats = compute_flaxsegment_log_mel(
          waveforms,
          sample_rate=cfg.sample_rate,
          n_mels=cfg.n_mels,
          n_fft=cfg.n_fft,
          win_length=cfg.win_length,
          hop_length=cfg.hop_length,
          fmin=cfg.fmin,
          fmax=cfg.fmax,
          causal=cfg.causal,
          apply_cmvn=cfg.apply_cmvn,
      )
      if self.architecture == "eres2_conformer_seg":
        h = F.silu(self.stem_norm(self.stem_conv(feats.unsqueeze(1))))
        h = self.stage0(h)
        h = self.stage1(h)
        bsz, ch, t_out, f_out = h.shape
        h = self.in_proj(
            h.permute(0, 2, 3, 1).reshape(bsz, t_out, ch * f_out)
        )
        for blk in self.blocks:
          h = blk(h)
        return h

      h = self.stem(feats)
      for blk in self.blocks:
        h = blk(h)
      return h

    def forward_with_scd(
        self, waveforms: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
      """Returns ``(powerset_log_probs [B,T,7], scd_logits [B,T])``."""
      h = self._encode_frames(waveforms)
      log_probs = F.log_softmax(self.powerset_head(h), dim=-1)
      if self.scd_head is not None:
        scd_logits = self.scd_head(h).squeeze(-1)
      else:
        scd_logits = torch.zeros(
            (log_probs.shape[0], log_probs.shape[1]),
            dtype=log_probs.dtype,
            device=log_probs.device,
        )
      return log_probs, scd_logits

    def forward(
        self,
        waveforms: torch.Tensor,
        return_scd: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
      """Computes ``(B, T, 7)`` powerset log-probs (and optional SCD logits)."""
      log_probs, scd_logits = self.forward_with_scd(waveforms)
      if return_scd:
        return log_probs, scd_logits
      return log_probs

    def to_multilabel(
        self, log_probs: torch.Tensor, soft: bool = True
    ) -> torch.Tensor:
      """Converts ``(B, T, 7)`` powerset log-probs to ``(B, T, 3)`` activity."""
      if soft:
        probs = torch.exp(log_probs)
      else:
        probs = F.one_hot(
            torch.argmax(log_probs, dim=-1), log_probs.shape[-1]
        ).float()
      return torch.matmul(probs, self.powerset_mapping.to(probs.dtype))

    def save_pretrained(self, output_dir: str) -> str:
      """Saves ``config.json`` and ``model.safetensors`` to ``output_dir``."""
      from safetensors.torch import save_file

      os.makedirs(output_dir, exist_ok=True)
      cfg_path = os.path.join(output_dir, "config.json")
      with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(self.config.to_dict(), fh, indent=2)
      sd = {
          k: v.detach().cpu().contiguous()
          for k, v in self.state_dict().items()
      }
      save_file(sd, os.path.join(output_dir, "model.safetensors"))
      return output_dir

    @classmethod
    def _adapt_state_dict(
        cls,
        raw: Dict[str, np.ndarray],
        target_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
      """Adapts either PyTorch or Flax safetensors dict to model keys."""
      adapted: Dict[str, torch.Tensor] = {}
      for raw_k, arr in raw.items():
        if raw_k in target_sd:
          adapted[raw_k] = torch.from_numpy(
              np.ascontiguousarray(arr, dtype=np.float32)
          )
          continue
        # Automatic Flax -> PyTorch naming & axis transposition fallback.
        k = raw_k
        if k.startswith("_batch_stats."):
          k = k[len("_batch_stats."):]
        if k.endswith(".kernel"):
          pt_k = k[:-len(".kernel")] + ".weight"
          if pt_k in target_sd:
            t_shape = tuple(target_sd[pt_k].shape)
            a_np = np.asarray(arr, dtype=np.float32)
            if a_np.ndim == 2 and a_np.T.shape == t_shape:
              a_np = a_np.T
            elif (
                a_np.ndim == 3
                and np.transpose(a_np, (2, 1, 0)).shape == t_shape
            ):
              a_np = np.transpose(a_np, (2, 1, 0))
            elif (
                a_np.ndim == 4
                and np.transpose(a_np, (3, 2, 0, 1)).shape == t_shape
            ):
              a_np = np.transpose(a_np, (3, 2, 0, 1))
            adapted[pt_k] = torch.from_numpy(np.ascontiguousarray(a_np))
            continue
        if k.endswith(".scale"):
          pt_k = k[:-len(".scale")] + ".weight"
          if pt_k in target_sd:
            adapted[pt_k] = torch.from_numpy(
                np.ascontiguousarray(arr, dtype=np.float32)
            )
            continue
        if k in target_sd:
          adapted[k] = torch.from_numpy(
              np.ascontiguousarray(arr, dtype=np.float32)
          )
      return adapted

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str = DEFAULT_FLAXSEGMENT_MODEL,
        device: str = "cpu",
        backend: str = "auto",
    ) -> Union["FlaxSegmentModel", "FlaxSegmentONNX"]:
      """Loads FlaxSegment from local directory, ONNX path, or HF Hub."""
      raw_spec = str(repo_or_path)
      b_mode = str(backend or "auto").strip().lower()

      if raw_spec.endswith(".onnx") and os.path.isfile(raw_spec):
        return FlaxSegmentONNX.from_pretrained(raw_spec)

      resolved = raw_spec
      if not os.path.isdir(resolved):
        model_root = os.environ.get(
            "DIARIZERS_MODEL_DIR", "/tmp/diarizers_models"
        )
        slug = resolved.split("/")[-1]
        for cand_dir in (
            os.path.join(model_root, "flaxsegment", slug),
            os.path.join(model_root, slug),
        ):
          if os.path.isdir(cand_dir) and os.path.isfile(
              os.path.join(cand_dir, "config.json")
          ):
            resolved = cand_dir
            break

      if os.path.isdir(resolved):
        cfg_path = os.path.join(resolved, "config.json")
        st_path = os.path.join(resolved, "model.safetensors")
        onnx_path = os.path.join(resolved, "model.onnx")
        if b_mode == "onnx" or (
            b_mode == "auto"
            and not os.path.isfile(st_path)
            and os.path.isfile(onnx_path)
        ):
          return FlaxSegmentONNX.from_pretrained(resolved)
        with open(cfg_path, "r", encoding="utf-8") as fh:
          cfg_dict = json.load(fh)
        raw_tensors = _read_safetensors_np(st_path)
      else:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=resolved, filename="config.json")
        if b_mode == "onnx":
          onnx_file = hf_hub_download(repo_id=resolved, filename="model.onnx")
          with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
          return FlaxSegmentONNX(
              onnx_file, FlaxSegmentConfig.from_dict(cfg_dict)
          )
        st_path = hf_hub_download(
            repo_id=resolved, filename="model.safetensors"
        )
        with open(cfg_path, "r", encoding="utf-8") as fh:
          cfg_dict = json.load(fh)
        raw_tensors = _read_safetensors_np(st_path)

      cfg = FlaxSegmentConfig.from_dict(cfg_dict)
      model = cls(cfg)
      adapted = cls._adapt_state_dict(raw_tensors, model.state_dict())
      missing, unexpected = model.load_state_dict(adapted, strict=False)
      if unexpected:
        raise ValueError(
            f"Unexpected FlaxSegment tensors ({len(unexpected)}): "
            f"{unexpected[:8]}"
        )
      if missing:
        non_buf = [m for m in missing if not m.endswith("powerset_mapping")]
        if non_buf:
          raise ValueError(
              f"Missing FlaxSegment tensors ({len(non_buf)}): {non_buf[:8]}"
          )
      model.to(device)
      model.eval()
      return model

else:  # pragma: no cover

  class FlaxSegmentModel:  # type: ignore
    """Placeholder when PyTorch is unavailable; use FlaxSegmentONNX."""

    is_flaxsegment_model: bool = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      raise ImportError(
          "FlaxSegmentModel requires PyTorch (`pip install torch`)."
      )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str = DEFAULT_FLAXSEGMENT_MODEL,
        device: str = "cpu",
        backend: str = "auto",
    ) -> "FlaxSegmentONNX":
      return FlaxSegmentONNX.from_pretrained(repo_or_path)


class FlaxSegmentONNX:
  """Zero-PyTorch, zero-JAX ONNX Runtime runner for exported FlaxSegment."""

  is_flaxsegment_model: bool = True
  is_onnx_runner: bool = True

  def __init__(
      self,
      onnx_path: str,
      config: Optional[FlaxSegmentConfig] = None,
      providers: Optional[List[str]] = None,
  ):
    try:
      import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
      raise ImportError(
          "FlaxSegmentONNX requires `onnxruntime`. Install via "
          '`pip install "diarizers[onnx]"` or `pip install onnxruntime`.'
      ) from exc

    self.onnx_path = str(onnx_path)
    self.config = config or FlaxSegmentConfig()
    self.causal = bool(self.config.causal)
    self.frame_rate_hz = float(self.config.frame_rate_hz)
    avail = ort.get_available_providers()
    if providers is None:
      providers = (
          ["CUDAExecutionProvider", "CPUExecutionProvider"]
          if "CUDAExecutionProvider" in avail
          else ["CPUExecutionProvider"]
      )
    self.session = ort.InferenceSession(self.onnx_path, providers=providers)
    self.input_name = self.session.get_inputs()[0].name
    self.output_names = [o.name for o in self.session.get_outputs()]

  def forward_with_scd(
      self, waveforms: Union[np.ndarray, Any]
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Runs ONNX inference -> ``(log_probs [B,T,7], scd_logits [B,T])``."""
    if torch is not None and isinstance(waveforms, torch.Tensor):
      arr = waveforms.detach().cpu().numpy().astype(np.float32)
    else:
      arr = np.asarray(waveforms, dtype=np.float32)
    if arr.ndim == 1:
      arr = arr[None, :]
    elif arr.ndim == 3 and arr.shape[1] == 1:
      arr = arr[:, 0, :]
    outputs = self.session.run(self.output_names, {self.input_name: arr})
    log_probs = np.asarray(outputs[0], dtype=np.float32)
    if len(outputs) >= 2:
      scd_logits = np.asarray(outputs[1], dtype=np.float32)
      if scd_logits.ndim == 3 and scd_logits.shape[-1] == 1:
        scd_logits = scd_logits[..., 0]
    else:
      scd_logits = np.zeros(
          (log_probs.shape[0], log_probs.shape[1]), dtype=np.float32
      )
    return log_probs, scd_logits

  def __call__(
      self,
      waveforms: Union[np.ndarray, Any],
      return_scd: bool = False,
  ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    log_probs, scd_logits = self.forward_with_scd(waveforms)
    if return_scd:
      return log_probs, scd_logits
    return log_probs

  def to_multilabel(
      self, log_probs: Union[np.ndarray, Any], soft: bool = True
  ) -> np.ndarray:
    if torch is not None and isinstance(log_probs, torch.Tensor):
      lp_np = log_probs.detach().cpu().numpy()
    else:
      lp_np = np.asarray(log_probs, dtype=np.float32)
    return powerset_log_probs_to_multilabel_np(lp_np, soft=soft)

  @classmethod
  def from_pretrained(
      cls,
      repo_or_path: str = DEFAULT_FLAXSEGMENT_MODEL,
      providers: Optional[List[str]] = None,
  ) -> "FlaxSegmentONNX":
    """Loads ``model.onnx`` + optional ``config.json`` from disk or HF Hub."""
    spec = str(repo_or_path)
    cfg = FlaxSegmentConfig()
    if os.path.isfile(spec) and spec.endswith(".onnx"):
      onnx_path = spec
      cfg_cand = os.path.join(os.path.dirname(spec), "config.json")
      if os.path.isfile(cfg_cand):
        with open(cfg_cand, "r", encoding="utf-8") as fh:
          cfg = FlaxSegmentConfig.from_dict(json.load(fh))
      return cls(onnx_path, config=cfg, providers=providers)
    if os.path.isdir(spec):
      onnx_path = os.path.join(spec, "model.onnx")
      cfg_cand = os.path.join(spec, "config.json")
      if os.path.isfile(cfg_cand):
        with open(cfg_cand, "r", encoding="utf-8") as fh:
          cfg = FlaxSegmentConfig.from_dict(json.load(fh))
      return cls(onnx_path, config=cfg, providers=providers)
    from huggingface_hub import hf_hub_download

    onnx_path = hf_hub_download(repo_id=spec, filename="model.onnx")
    try:
      cfg_path = hf_hub_download(repo_id=spec, filename="config.json")
      with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = FlaxSegmentConfig.from_dict(json.load(fh))
    except Exception:
      pass
    return cls(onnx_path, config=cfg, providers=providers)
