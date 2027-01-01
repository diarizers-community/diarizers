"""Apache-2.0 standalone PyTorch & ONNX backend for FlaxSegment models.

Loads pretrained ``FlaxSegment`` speaker segmentation checkpoints
(``config.json`` + ``model.safetensors`` or ``model_fp32.onnx`` /
``model_int8.onnx`` / ``model.onnx``) with zero JAX dependency and zero
Hugging Face authentication token required.

Exact 1-to-1 PyTorch & ONNX mirror of all 6 ``FlaxSegment`` architectures:
  - ``sincnet_bilstm``
  - ``fbank_conformer_small``
  - ``fbank_conformer_base``
  - ``fbank_conformer_causal`` (strictly causal + stateful streaming cache)
  - ``eres2_conformer_seg``
  - ``whisper_enc_powerset``

Contract (shared across all FlaxSegment architectures):
  - Sample rate: 16 kHz mono float32 waveforms ``(B, T_wav)``
  - Output frame rate: 50 Hz (stride 320 samples = 20 ms -> 500 frames / 10s)
  - Powerset output: ``(B, T, 7)`` log-probabilities over 7 speaker states
    (silence, spk0, spk1, spk2, spk0+1, spk0+2, spk1+2)
  - Auxiliary SCD output: ``(B, T)`` frame-level speaker-change logits
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    "whisper_enc_powerset",
)

DEFAULT_FLAXSEGMENT_MODEL = (
    "diarizers-community/flaxsegment-whisper-tiny-enc-powerset"
)
DEFAULT_FLAXSEGMENT_EDGE_MODEL = (
    "diarizers-community/flaxsegment-eres2-conformer"
)
DEFAULT_FLAXSEGMENT_SMALL_MODEL = (
    "diarizers-community/flaxsegment-fbank-conformer-small"
)
DEFAULT_FLAXSEGMENT_CAUSAL_MODEL = (
    "diarizers-community/flaxsegment-fbank-conformer-causal"
)

_ONNX_FILENAMES = ("model_fp32.onnx", "model.onnx", "model_int8.onnx")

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
        m_cfg = cfg.get("model")
        if (
            isinstance(m_cfg, dict)
            and m_cfg.get("architecture") in FLAXSEGMENT_ARCHITECTURES
        ):
          return True
      except Exception:
        return False
    for fn in _ONNX_FILENAMES:
      if os.path.isfile(os.path.join(name, fn)):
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
  cand.sort(key=lambda item: (-item[1], item[0]))
  selected: List[Tuple[int, float]] = []
  for idx, conf in cand:
    if all(abs(idx - s_idx) >= min_dist for s_idx, _ in selected):
      selected.append((idx, conf))
  selected.sort(key=lambda item: item[0])
  return [
      (float(idx) * float(frame_dt), float(conf)) for idx, conf in selected
  ]


def _make_periodic_hann_np(win_length: int) -> np.ndarray:
  n = np.arange(win_length, dtype=np.float64)
  return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_length))).astype(
      np.float32
  )


def _build_dft_conv_kernels_np(
    n_fft: int = 512,
    win_length: int = 400,
) -> np.ndarray:
  """Builds fixed real+imag windowed DFT basis ``(win_length, 1, 2F)``."""
  n_freqs = n_fft // 2 + 1
  window = _make_periodic_hann_np(win_length).astype(np.float64)
  n = np.arange(win_length, dtype=np.float64)[:, None]
  k = np.arange(n_freqs, dtype=np.float64)[None, :]
  angles = 2.0 * np.pi * n * k / float(n_fft)
  cos_b = window[:, None] * np.cos(angles)
  sin_b = window[:, None] * (-np.sin(angles))
  basis = np.concatenate([cos_b, sin_b], axis=-1)
  return basis[:, None, :].astype(np.float32)


def _pad_waveform_to_stride_np(
    waveform: np.ndarray,
    frame_stride: int = 320,
) -> Tuple[np.ndarray, int]:
  """Right-pads ``(B, T)`` or ``(T,)`` waveform to a multiple of stride."""
  arr = np.asarray(waveform, dtype=np.float32)
  squeeze = arr.ndim == 1
  if squeeze:
    arr = arr[None, :]
  orig_len = int(arr.shape[1])
  pad = frame_stride if orig_len == 0 else ((-orig_len) % frame_stride)
  if pad > 0:
    arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
  return (arr[0] if squeeze else arr), orig_len


@dataclasses.dataclass
class FlaxSegmentConfig:
  """Unified configuration covering all 6 FlaxSegment architectures."""

  model_type: str = "flaxsegment"
  name: str = "flaxsegment_model"
  architecture: str = "fbank_conformer_base"
  num_classes: int = 7
  sample_rate: int = 16000
  frame_stride_samples: int = 320
  frame_rate_hz: float = 50.0
  chunk_duration_sec: float = 10.0
  n_mels: int = 80
  n_fft: int = 512
  win_length: int = 400
  hop_length: int = 160
  fmin: float = 20.0
  fmax: float = 7600.0
  eps: float = 1e-6

  # Conformer / MLP / Subsampling hyperparameters
  d_model: int = 256
  num_layers: int = 6
  num_heads: int = 4
  ffn_mult: int = 4
  conv_kernel_size: int = 15
  subsampling_channels: int = 32
  head_hidden_dim: int = 256
  causal: bool = False
  max_cache_frames: int = 100
  has_scd_head: bool = True

  # SincNet + BiLSTM hyperparameters
  sincnet_out_channels: int = 80
  sincnet_kernel_size: int = 251
  sincnet_hidden_channels: int = 60
  lstm_hidden: int = 128
  lstm_layers: int = 4
  mlp_hidden_dim: int = 128

  # ERes2Net + Conformer hyperparameters
  eres2_channels: List[int] = dataclasses.field(
      default_factory=lambda: [32, 64, 96]
  )
  eres2_num_blocks: List[int] = dataclasses.field(
      default_factory=lambda: [2, 2, 2]
  )
  eres2_scale: int = 4
  eres2_se_reduction: int = 4

  # Whisper encoder + powerset head hyperparameters
  whisper_model_id: str = "openai/whisper-tiny"
  whisper_d_model: int = 384
  whisper_encoder_layers: int = 4
  whisper_encoder_heads: int = 6
  whisper_encoder_ffn_dim: int = 1536
  whisper_max_source_positions: int = 1500
  whisper_head_layers: int = 2
  whisper_head_dim: int = 192

  @property
  def frame_dt(self) -> float:
    return float(self.frame_stride_samples) / float(max(1, self.sample_rate))

  @property
  def frames_per_chunk(self) -> int:
    return int(
        round(float(self.chunk_duration_sec) * float(self.frame_rate_hz))
    )

  def to_dict(self) -> Dict[str, Any]:
    """Serializes to FlaxSegment's canonical nested ``config.json`` schema."""
    return {
        "model_type": self.model_type,
        "name": self.name,
        "audio": {
            "sample_rate": int(self.sample_rate),
            "chunk_duration_sec": float(self.chunk_duration_sec),
            "frame_stride_samples": int(self.frame_stride_samples),
            "n_fft": int(self.n_fft),
            "win_length": int(self.win_length),
            "hop_length": int(self.hop_length),
            "n_mels": int(self.n_mels),
            "fmin": float(self.fmin),
            "fmax": float(self.fmax),
            "eps": float(self.eps),
        },
        "model": {
            "architecture": self.architecture,
            "num_powerset_classes": int(self.num_classes),
            "enable_scd_head": bool(self.has_scd_head),
            "d_model": int(self.d_model),
            "num_layers": int(self.num_layers),
            "num_heads": int(self.num_heads),
            "conv_kernel_size": int(self.conv_kernel_size),
            "ffn_expansion": int(self.ffn_mult),
            "subsampling_channels": int(self.subsampling_channels),
            "head_hidden_dim": int(self.head_hidden_dim),
            "causal": bool(self.causal),
            "max_cache_frames": int(self.max_cache_frames),
            "sincnet_out_channels": int(self.sincnet_out_channels),
            "sincnet_kernel_size": int(self.sincnet_kernel_size),
            "sincnet_hidden_channels": int(self.sincnet_hidden_channels),
            "bilstm_hidden_size": int(self.lstm_hidden),
            "bilstm_num_layers": int(self.lstm_layers),
            "mlp_hidden_dim": int(self.mlp_hidden_dim),
            "eres2_channels": list(self.eres2_channels),
            "eres2_num_blocks": list(self.eres2_num_blocks),
            "eres2_scale": int(self.eres2_scale),
            "eres2_se_reduction": int(self.eres2_se_reduction),
            "whisper_model_id": str(self.whisper_model_id),
            "whisper_d_model": int(self.whisper_d_model),
            "whisper_encoder_layers": int(self.whisper_encoder_layers),
            "whisper_encoder_heads": int(self.whisper_encoder_heads),
            "whisper_encoder_ffn_dim": int(self.whisper_encoder_ffn_dim),
            "whisper_max_source_positions": int(
                self.whisper_max_source_positions
            ),
            "whisper_head_layers": int(self.whisper_head_layers),
            "whisper_head_dim": int(self.whisper_head_dim),
        },
    }

  @classmethod
  def for_architecture(
      cls, architecture: str, **overrides: Any
  ) -> "FlaxSegmentConfig":
    """Builds canonical preset hyperparameters for any of 6 architectures."""
    arch = str(architecture).strip().lower()
    if arch not in FLAXSEGMENT_ARCHITECTURES:
      raise ValueError(
          f"Unknown FlaxSegment architecture '{architecture}'. "
          f"Choose one of: {', '.join(FLAXSEGMENT_ARCHITECTURES)}."
      )
    presets: Dict[str, Dict[str, Any]] = {
        "sincnet_bilstm": {
            "name": "sincnet_bilstm",
            "architecture": "sincnet_bilstm",
            "sincnet_out_channels": 80,
            "sincnet_kernel_size": 251,
            "sincnet_hidden_channels": 60,
            "lstm_hidden": 128,
            "lstm_layers": 4,
            "mlp_hidden_dim": 128,
            "d_model": 128,
            "causal": False,
        },
        "fbank_conformer_small": {
            "name": "fbank_conformer_small",
            "architecture": "fbank_conformer_small",
            "d_model": 192,
            "num_layers": 4,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "ffn_mult": 4,
            "subsampling_channels": 32,
            "head_hidden_dim": 192,
            "causal": False,
        },
        "fbank_conformer_base": {
            "name": "fbank_conformer_base",
            "architecture": "fbank_conformer_base",
            "d_model": 256,
            "num_layers": 6,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "ffn_mult": 4,
            "subsampling_channels": 32,
            "head_hidden_dim": 256,
            "causal": False,
        },
        "fbank_conformer_causal": {
            "name": "fbank_conformer_causal",
            "architecture": "fbank_conformer_causal",
            "d_model": 200,
            "num_layers": 4,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "ffn_mult": 4,
            "subsampling_channels": 48,
            "head_hidden_dim": 200,
            "causal": True,
            "max_cache_frames": 100,
        },
        "eres2_conformer_seg": {
            "name": "eres2_conformer_seg",
            "architecture": "eres2_conformer_seg",
            "d_model": 240,
            "num_layers": 4,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "ffn_mult": 4,
            "head_hidden_dim": 240,
            "eres2_channels": [32, 64, 96],
            "eres2_num_blocks": [2, 2, 2],
            "eres2_scale": 4,
            "eres2_se_reduction": 4,
            "causal": False,
        },
        "whisper_enc_powerset": {
            "name": "whisper_enc_powerset",
            "architecture": "whisper_enc_powerset",
            "whisper_model_id": "openai/whisper-tiny",
            "whisper_d_model": 384,
            "whisper_encoder_layers": 4,
            "whisper_encoder_heads": 6,
            "whisper_encoder_ffn_dim": 1536,
            "whisper_max_source_positions": 1500,
            "whisper_head_layers": 2,
            "whisper_head_dim": 192,
            "num_heads": 4,
            "conv_kernel_size": 15,
            "ffn_mult": 4,
            "head_hidden_dim": 192,
            "causal": False,
        },
    }
    params = dict(presets[arch])
    # Accept legacy aliases in overrides cleanly
    alias_map = {
        "stem_channels": "subsampling_channels",
        "ffn_expansion": "ffn_mult",
        "num_powerset_classes": "num_classes",
        "bilstm_hidden_size": "lstm_hidden",
        "bilstm_num_layers": "lstm_layers",
        "enable_scd_head": "has_scd_head",
    }
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    for k, v in overrides.items():
      mapped_k = alias_map.get(k, k)
      if mapped_k in valid_fields:
        params[mapped_k] = v
    return cls(**params)

  @classmethod
  def from_dict(cls, raw: Dict[str, Any]) -> "FlaxSegmentConfig":
    """Parses either FlaxSegment's nested config.json or a flat dict."""
    if not isinstance(raw, dict):
      return cls()
    merged: Dict[str, Any] = {}
    if "name" in raw:
      merged["name"] = raw["name"]
    audio_d = raw.get("audio")
    model_d = raw.get("model")
    if isinstance(audio_d, dict):
      merged.update(audio_d)
    if isinstance(model_d, dict):
      merged.update(model_d)
    for k, v in raw.items():
      if k not in ("audio", "model", "loss", "data", "train"):
        merged[k] = v

    arch = str(merged.pop("architecture", "fbank_conformer_base"))
    if arch in FLAXSEGMENT_ARCHITECTURES:
      cfg = cls.for_architecture(arch, **merged)
    else:
      merged["architecture"] = arch
      valid = {f.name for f in dataclasses.fields(cls)}
      cfg = cls(**{k: v for k, v in merged.items() if k in valid})
    sr = max(1, int(cfg.sample_rate))
    stride = max(1, int(cfg.frame_stride_samples))
    cfg.frame_rate_hz = float(sr) / float(stride)
    return cfg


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
    log_offset: float = 1e-6,
    wav_cache: Optional[Any] = None,
) -> Any:
  """Computes exact 100 Hz ``(B, T_mel, n_mels)`` FlaxSegment log-Mel Fbank.

  Uses fixed Conv1D DFT kernels matching FlaxSegment's
  ``DifferentiableLogMelFbank`` and ``TorchLogMelFbank`` bit-for-bit.
  """
  mel_fb = flaxspeaker_encoder.build_slaney_mel_filterbank(
      sample_rate=sample_rate,
      n_fft=n_fft,
      n_mels=n_mels,
      fmin=fmin,
      fmax=fmax,
  ).T.copy()  # (n_freqs, n_mels)
  dft_np = _build_dft_conv_kernels_np(n_fft=n_fft, win_length=win_length)
  n_freqs = n_fft // 2 + 1
  pad_total = win_length - hop_length

  is_torch = torch is not None and isinstance(waveforms, torch.Tensor)
  if is_torch:
    wav = waveforms.float()
    if wav.ndim == 1:
      wav = wav.unsqueeze(0)
    elif wav.ndim == 3 and wav.shape[1] == 1:
      wav = wav.squeeze(1)
    bsz = wav.shape[0]
    if causal:
      cache = (
          torch.zeros((bsz, pad_total), dtype=wav.dtype, device=wav.device)
          if wav_cache is None
          else wav_cache
      )
      padded = torch.cat([cache, wav], dim=1)
    else:
      pad_l = pad_total // 2
      pad_r = pad_total - pad_l
      padded = F.pad(wav, (pad_l, pad_r))
    dft_pt = torch.from_numpy(np.transpose(dft_np, (2, 1, 0)).copy()).to(
        device=wav.device, dtype=wav.dtype
    )
    mel_t = torch.from_numpy(mel_fb).to(device=wav.device, dtype=wav.dtype)
    spec_ri = F.conv1d(
        padded.unsqueeze(1), dft_pt, stride=hop_length
    ).transpose(1, 2)
    real = spec_ri[..., :n_freqs]
    imag = spec_ri[..., n_freqs:]
    power = real * real + imag * imag
    mel = torch.matmul(power, mel_t)
    return torch.log(mel + float(log_offset))

  arr = np.asarray(waveforms, dtype=np.float32)
  if arr.ndim == 1:
    arr = arr[None, :]
  elif arr.ndim == 3 and arr.shape[1] == 1:
    arr = arr[:, 0, :]
  bsz = arr.shape[0]
  if causal:
    cache_np = (
        np.zeros((bsz, pad_total), dtype=np.float32)
        if wav_cache is None
        else np.asarray(wav_cache, dtype=np.float32)
    )
    padded_np = np.concatenate([cache_np, arr], axis=1)
  else:
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    padded_np = np.pad(arr, ((0, 0), (pad_l, pad_r)), mode="constant")
  n_frames = (padded_np.shape[1] - win_length) // hop_length + 1
  frames = np.stack(
      [
          padded_np[:, i * hop_length:i * hop_length + win_length]
          for i in range(n_frames)
      ],
      axis=1,
  )
  spec_ri_np = frames @ dft_np[:, 0, :]
  real_np = spec_ri_np[..., :n_freqs]
  imag_np = spec_ri_np[..., n_freqs:]
  power_np = real_np * real_np + imag_np * imag_np
  mel_np = np.matmul(power_np, mel_fb)
  return np.log(mel_np + float(log_offset)).astype(np.float32)


def _read_safetensors_np(path: str) -> Dict[str, np.ndarray]:
  from safetensors.numpy import load_file as st_load

  return st_load(path)


if nn is not None:

  def _alibi_slopes_pt(
      num_heads: int, device: torch.device
  ) -> torch.Tensor:
    closest_pow2 = 2 ** math.floor(math.log2(max(num_heads, 1)))
    base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < num_heads:
      extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
      extra = [
          extra_base ** (2 * i + 1) for i in range(num_heads - closest_pow2)
      ]
      slopes.extend(extra)
    return torch.tensor(
        slopes[:num_heads], dtype=torch.float32, device=device
    )

  class _TorchLogMelFbank(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchLogMelFbank``."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        fmin: float = 20.0,
        fmax: float = 7600.0,
        eps: float = 1e-6,
        causal: bool = False,
    ) -> None:
      super().__init__()
      self.win_length = win_length
      self.hop_length = hop_length
      self.n_freqs = n_fft // 2 + 1
      self.eps = eps
      self.causal = causal

      dft_np = _build_dft_conv_kernels_np(n_fft=n_fft, win_length=win_length)
      dft_pt = np.transpose(dft_np, (2, 1, 0)).copy()
      mel_np = flaxspeaker_encoder.build_slaney_mel_filterbank(
          sample_rate=sample_rate,
          n_fft=n_fft,
          n_mels=n_mels,
          fmin=fmin,
          fmax=fmax,
      ).T.copy()
      self.register_buffer(
          "dft_kernel", torch.from_numpy(dft_pt), persistent=False
      )
      self.register_buffer(
          "mel_fb", torch.from_numpy(mel_np), persistent=False
      )

    def forward(
        self,
        waveform: torch.Tensor,
        wav_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
      bsz = waveform.shape[0]
      pad_total = self.win_length - self.hop_length
      next_cache: Optional[torch.Tensor] = None
      if self.causal:
        cache = (
            torch.zeros(
                (bsz, pad_total),
                dtype=waveform.dtype,
                device=waveform.device,
            )
            if wav_cache is None
            else wav_cache
        )
        padded = torch.cat([cache, waveform], dim=1)
        next_cache = padded[:, -pad_total:] if pad_total > 0 else cache
      else:
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        padded = F.pad(waveform, (pad_l, pad_r))
      spec_ri = F.conv1d(
          padded.unsqueeze(1), self.dft_kernel, stride=self.hop_length
      ).transpose(1, 2)
      real = spec_ri[..., :self.n_freqs]
      imag = spec_ri[..., self.n_freqs:]
      power = real * real + imag * imag
      mel = torch.matmul(power, self.mel_fb)
      return torch.log(mel + self.eps), next_cache

  class _TorchWhisperLogMelFbank(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchWhisperLogMelFbank``."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
    ) -> None:
      super().__init__()
      self.n_fft = n_fft
      self.hop_length = hop_length
      self.n_freqs = n_fft // 2 + 1
      dft_np = _build_dft_conv_kernels_np(n_fft=n_fft, win_length=win_length)
      dft_pt = np.transpose(dft_np, (2, 1, 0)).copy()
      mel_np = flaxspeaker_encoder.build_slaney_mel_filterbank(
          sample_rate=sample_rate,
          n_fft=n_fft,
          n_mels=n_mels,
          fmin=0.0,
          fmax=float(sample_rate) / 2.0,
      ).T.copy()
      self.register_buffer(
          "dft_kernel", torch.from_numpy(dft_pt), persistent=False
      )
      self.register_buffer(
          "mel_fb", torch.from_numpy(mel_np), persistent=False
      )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
      pad = self.n_fft // 2
      left = torch.flip(waveform[:, 1:pad + 1], dims=[1])
      right = torch.flip(waveform[:, -(pad + 1):-1], dims=[1])
      padded = torch.cat([left, waveform, right], dim=1)
      spec_ri = F.conv1d(
          padded.unsqueeze(1), self.dft_kernel, stride=self.hop_length
      ).transpose(1, 2)
      spec_ri = spec_ri[:, :-1, :]
      power = (
          spec_ri[..., :self.n_freqs].square()
          + spec_ri[..., self.n_freqs:].square()
      )
      mel = torch.matmul(power, self.mel_fb)
      log_spec = torch.log(torch.clamp(mel, min=1e-10)) / math.log(10.0)
      max_val = log_spec.amax(dim=(1, 2), keepdim=True)
      log_spec = torch.maximum(log_spec, max_val - 8.0)
      return (log_spec + 4.0) / 4.0

  class _TorchSincConv1d(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchSincConv1d``."""

    def __init__(
        self,
        out_channels: int = 80,
        kernel_size: int = 251,
        stride: int = 10,
        sample_rate: int = 16000,
        min_low_hz: float = 50.0,
        min_band_hz: float = 50.0,
    ) -> None:
      super().__init__()
      self.out_channels = out_channels
      self.kernel_size = kernel_size
      self.stride = stride
      self.sample_rate = sample_rate
      self.min_low_hz = min_low_hz
      self.min_band_hz = min_band_hz
      self.low_hz = nn.Parameter(torch.zeros(out_channels))
      self.band_hz = nn.Parameter(torch.zeros(out_channels))

      half = (kernel_size - 1) // 2
      n_lin = np.linspace(0, half - 1, half, dtype=np.float64)
      win_h = (
          0.54 - 0.46 * np.cos(2.0 * np.pi * n_lin / float(kernel_size - 1))
      ).astype(np.float32)
      t_r = (
          np.arange(-half, 0, dtype=np.float64) / float(sample_rate)
      ).astype(np.float32)
      self.register_buffer(
          "window_half", torch.from_numpy(win_h), persistent=False
      )
      self.register_buffer("t_right", torch.from_numpy(t_r), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      low = self.min_low_hz + torch.abs(self.low_hz)
      high = torch.clamp(
          low + self.min_band_hz + torch.abs(self.band_hz),
          min=self.min_low_hz + self.min_band_hz,
          max=float(self.sample_rate) / 2.0,
      )
      band = torch.clamp(high - low, min=1.0)
      t_r = self.t_right.unsqueeze(0)
      win_h = self.window_half.unsqueeze(0)
      f_low = 2.0 * math.pi * low.unsqueeze(1) * t_r
      f_high = 2.0 * math.pi * high.unsqueeze(1) * t_r
      bp_left = (
          (torch.sin(f_high) - torch.sin(f_low))
          / (2.0 * math.pi * band.unsqueeze(1) * t_r)
      ) * win_h
      bp_center = torch.ones(
          (self.out_channels, 1), dtype=x.dtype, device=x.device
      )
      bp_right = torch.flip(bp_left, dims=[1])
      filters = torch.cat([bp_left, bp_center, bp_right], dim=1)
      filters = filters * (2.0 * band.unsqueeze(1) / float(self.sample_rate))
      kernel = filters.unsqueeze(1)
      pad = (self.kernel_size - 1) // 2
      return F.conv1d(x, kernel, stride=self.stride, padding=pad)

  class _TorchConv2dSubsampling2x(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchConv2dSubsampling2x``."""

    def __init__(
        self,
        d_model: int,
        channels: int = 32,
        n_mels: int = 80,
        causal: bool = False,
    ) -> None:
      super().__init__()
      self.channels = channels
      self.n_mels = n_mels
      self.causal = causal
      self.conv1 = nn.Conv2d(1, channels, (3, 3), stride=(2, 2), padding=0)
      self.ln1 = nn.LayerNorm(channels, eps=1e-5)
      self.conv2 = nn.Conv2d(
          channels, channels, (3, 3), stride=(1, 2), padding=0
      )
      self.ln2 = nn.LayerNorm(channels, eps=1e-5)
      f_out = (n_mels // 4) * channels
      self.out_proj = nn.Linear(f_out, d_model)
      self.out_ln = nn.LayerNorm(d_model, eps=1e-5)

    def forward(
        self,
        fbank: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
      bsz = fbank.shape[0]
      h = fbank.unsqueeze(1)
      if self.causal:
        c1_prev = (
            torch.zeros(
                (bsz, 1, 1, self.n_mels), dtype=h.dtype, device=h.device
            )
            if cache is None
            else cache["conv1"]
        )
        h1_in = torch.cat([c1_prev, h], dim=2)
        next_c1 = h1_in[:, :, -1:, :]
        h = self.conv1(F.pad(h1_in, (1, 1, 0, 0)))
      else:
        next_c1 = None
        h = self.conv1(F.pad(h, (1, 1, 1, 1)))
      h = F.silu(self.ln1(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)

      f_mid = h.shape[3]
      if self.causal:
        c2_prev = (
            torch.zeros(
                (bsz, self.channels, 2, f_mid),
                dtype=h.dtype,
                device=h.device,
            )
            if cache is None
            else cache["conv2"]
        )
        h2_in = torch.cat([c2_prev, h], dim=2)
        next_c2 = h2_in[:, :, -2:, :]
        h = self.conv2(F.pad(h2_in, (1, 1, 0, 0)))
      else:
        next_c2 = None
        h = self.conv2(F.pad(h, (1, 1, 1, 1)))
      h = F.silu(self.ln2(h.permute(0, 2, 3, 1)))
      t_out = h.shape[1]
      h = self.out_ln(self.out_proj(h.reshape(bsz, t_out, -1)))
      next_cache = (
          {"conv1": next_c1, "conv2": next_c2} if self.causal else None
      )
      return h, next_cache

  class _TorchDepthwiseConvModule(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchDepthwiseConvModule``."""

    def __init__(
        self, d_model: int, kernel_size: int = 15, causal: bool = False
    ) -> None:
      super().__init__()
      self.d_model = d_model
      self.kernel_size = kernel_size
      self.causal = causal
      self.pre_ln = nn.LayerNorm(d_model, eps=1e-5)
      self.pw1 = nn.Linear(d_model, 2 * d_model)
      self.dw_conv = nn.Conv1d(
          d_model, d_model, kernel_size=kernel_size, groups=d_model, padding=0
      )
      self.post_ln = nn.LayerNorm(d_model, eps=1e-5)
      self.pw2 = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, cache: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
      bsz, _, dim = x.shape
      h_a, h_b = torch.chunk(self.pw1(self.pre_ln(x)), 2, dim=-1)
      h = h_a * torch.sigmoid(h_b)
      pad_len = self.kernel_size - 1
      if self.causal:
        if cache is None:
          cache = torch.zeros(
              (bsz, pad_len, dim), dtype=h.dtype, device=h.device
          )
        h_cat = torch.cat([cache, h], dim=1)
        next_cache = h_cat[:, -pad_len:, :] if pad_len > 0 else cache
        h_conv = self.dw_conv(h_cat.transpose(1, 2)).transpose(1, 2)
      else:
        next_cache = None
        pad_l = pad_len // 2
        pad_r = pad_len - pad_l
        h_pad = F.pad(h.transpose(1, 2), (pad_l, pad_r))
        h_conv = self.dw_conv(h_pad).transpose(1, 2)
      return self.pw2(F.silu(self.post_ln(h_conv))), next_cache

  class _TorchStreamingMHSA(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ALiBi streaming MHSA."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        causal: bool = False,
        max_cache_frames: int = 100,
    ) -> None:
      super().__init__()
      self.d_model = d_model
      self.num_heads = num_heads
      self.head_dim = d_model // num_heads
      self.causal = causal
      self.max_cache_frames = max_cache_frames
      self.ln = nn.LayerNorm(d_model, eps=1e-5)
      self.q_proj = nn.Linear(d_model, d_model, bias=False)
      self.k_proj = nn.Linear(d_model, d_model, bias=False)
      self.v_proj = nn.Linear(d_model, d_model, bias=False)
      self.out_proj = nn.Linear(d_model, d_model, bias=True)
      self.register_buffer(
          "alibi_slopes",
          _alibi_slopes_pt(num_heads, torch.device("cpu")),
          persistent=False,
      )

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
      bsz, t_len, dim = x.shape
      h = self.ln(x)
      q = self.q_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      k = self.k_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      v = self.v_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      scale = 1.0 / math.sqrt(float(self.head_dim))
      slopes = self.alibi_slopes

      if self.causal:
        w = self.max_cache_frames
        if cache is None:
          k_cache = torch.zeros(
              (bsz, w, self.num_heads, self.head_dim),
              dtype=k.dtype,
              device=k.device,
          )
          v_cache = torch.zeros(
              (bsz, w, self.num_heads, self.head_dim),
              dtype=v.dtype,
              device=v.device,
          )
          valid_len = torch.zeros((bsz,), dtype=torch.int32, device=k.device)
        else:
          k_cache = cache["k"]
          v_cache = cache["v"]
          valid_len = cache["valid_len"]

        k_all = torch.cat([k_cache, k], dim=1)
        v_all = torch.cat([v_cache, v], dim=1)
        total_k = w + t_len
        q_pos = (
            torch.arange(t_len, dtype=torch.int32, device=x.device)
            .unsqueeze(1)
            + w
        )
        k_pos = torch.arange(
            total_k, dtype=torch.int32, device=x.device
        ).unsqueeze(0)
        rel_dist = q_pos - k_pos
        win_ok = (rel_dist >= 0) & (rel_dist <= w)
        min_valid_k = (w - valid_len).view(bsz, 1, 1)
        valid_ok = k_pos.unsqueeze(0) >= min_valid_k
        mask = win_ok.unsqueeze(0) & valid_ok
        alibi = -slopes.view(1, self.num_heads, 1, 1) * torch.clamp(
            rel_dist, min=0
        ).to(torch.float32).view(1, 1, t_len, total_k)
        logits = torch.einsum("bthd,bshd->bhts", q, k_all) * scale + alibi
        logits = logits.masked_fill(~mask.unsqueeze(1), -1e9)
        probs = F.softmax(logits, dim=-1)
        ctx = torch.einsum("bhts,bshd->bthd", probs, v_all)
        next_cache: Optional[Dict[str, torch.Tensor]] = {
            "k": k_all[:, -w:, :, :],
            "v": v_all[:, -w:, :, :],
            "valid_len": torch.clamp(valid_len + t_len, max=w),
        }
      else:
        q_pos = torch.arange(
            t_len, dtype=torch.int32, device=x.device
        ).unsqueeze(1)
        k_pos = torch.arange(
            t_len, dtype=torch.int32, device=x.device
        ).unsqueeze(0)
        abs_dist = torch.abs(q_pos - k_pos).to(torch.float32)
        alibi = -slopes.view(1, self.num_heads, 1, 1) * abs_dist.view(
            1, 1, t_len, t_len
        )
        logits = torch.einsum("bthd,bshd->bhts", q, k) * scale + alibi
        probs = F.softmax(logits, dim=-1)
        ctx = torch.einsum("bhts,bshd->bthd", probs, v)
        next_cache = None

      return self.out_proj(ctx.reshape(bsz, t_len, dim)), next_cache

  class _TorchFFN(nn.Module):

    def __init__(self, d_model: int, expansion: int = 4) -> None:
      super().__init__()
      self.ln = nn.LayerNorm(d_model, eps=1e-5)
      self.fc1 = nn.Linear(d_model, d_model * expansion)
      self.fc2 = nn.Linear(d_model * expansion, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.fc2(F.silu(self.fc1(self.ln(x))))

  class _TorchConformerBlock(nn.Module):
    """Bit-exact PyTorch mirror of FlaxSegment ``TorchConformerBlock``."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        conv_kernel_size: int = 15,
        ffn_expansion: int = 4,
        causal: bool = False,
        max_cache_frames: int = 100,
    ) -> None:
      super().__init__()
      self.causal = causal
      self.ffn1 = _TorchFFN(d_model, ffn_expansion)
      self.mhsa = _TorchStreamingMHSA(
          d_model,
          num_heads,
          causal=causal,
          max_cache_frames=max_cache_frames,
      )
      self.conv = _TorchDepthwiseConvModule(
          d_model, kernel_size=conv_kernel_size, causal=causal
      )
      self.ffn2 = _TorchFFN(d_model, ffn_expansion)

    def forward(
        self, x: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
      attn_c = None if cache is None else cache.get("attn")
      conv_c = None if cache is None else cache.get("conv")
      x = x + 0.5 * self.ffn1(x)
      attn_out, next_attn = self.mhsa(x, attn_c)
      x = x + attn_out
      conv_out, next_conv = self.conv(x, conv_c)
      x = x + conv_out
      x = x + 0.5 * self.ffn2(x)
      next_c = {"attn": next_attn, "conv": next_conv} if self.causal else None
      return x, next_c

  class _TorchPowersetSCDHead(nn.Module):

    def __init__(
        self, in_dim: int, hidden_dim: int = 192, num_classes: int = 7
    ) -> None:
      super().__init__()
      self.final_ln = nn.LayerNorm(in_dim, eps=1e-5)
      self.head_fc = nn.Linear(in_dim, hidden_dim)
      self.powerset_proj = nn.Linear(hidden_dim, num_classes)
      self.scd_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
      h = F.silu(self.head_fc(self.final_ln(x)))
      ps_lp = F.log_softmax(self.powerset_proj(h), dim=-1)
      scd_lg = self.scd_proj(h).squeeze(-1)
      return ps_lp, scd_lg

  class _TorchSERes2Block2D(nn.Module):

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: Tuple[int, int] = (1, 1),
        scale: int = 4,
        se_reduction: int = 4,
    ) -> None:
      super().__init__()
      self.scale = scale
      width = channels // scale
      self.conv1 = nn.Conv2d(
          in_channels, channels, (3, 3), stride=stride, padding=1, bias=False
      )
      self.ln1 = nn.LayerNorm(channels, eps=1e-5)
      self.res2_convs = nn.ModuleList([
          nn.Conv2d(width, width, (3, 3), stride=(1, 1), padding=1, bias=False)
          for _ in range(scale - 1)
      ])
      self.res2_lns = nn.ModuleList(
          [nn.LayerNorm(width, eps=1e-5) for _ in range(scale - 1)]
      )
      self.conv3 = nn.Conv2d(channels, channels, (1, 1), bias=False)
      self.ln3 = nn.LayerNorm(channels, eps=1e-5)
      se_hid = max(channels // se_reduction, 8)
      self.se_fc1 = nn.Linear(channels, se_hid)
      self.se_fc2 = nn.Linear(se_hid, channels)
      if stride != (1, 1) or in_channels != channels:
        self.shortcut_conv: Optional[nn.Conv2d] = nn.Conv2d(
            in_channels, channels, (1, 1), stride=stride, bias=False
        )
        self.shortcut_ln: Optional[nn.LayerNorm] = nn.LayerNorm(
            channels, eps=1e-5
        )
      else:
        self.shortcut_conv = None
        self.shortcut_ln = None

    @staticmethod
    def _ln_nchw(x: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
      return ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      h = F.silu(self._ln_nchw(self.conv1(x), self.ln1))
      splits = torch.chunk(h, self.scale, dim=1)
      ys: List[torch.Tensor] = [splits[0]]
      for idx in range(1, self.scale):
        cur = splits[idx] if idx == 1 else (splits[idx] + ys[-1])
        cur = F.silu(
            self._ln_nchw(self.res2_convs[idx - 1](cur), self.res2_lns[idx - 1])
        )
        ys.append(cur)
      h = self._ln_nchw(self.conv3(torch.cat(ys, dim=1)), self.ln3)
      se = h.mean(dim=3, keepdim=True).permute(0, 2, 3, 1)
      se = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(se)))).permute(
          0, 3, 1, 2
      )
      h = h * se
      if self.shortcut_conv is not None and self.shortcut_ln is not None:
        res = self._ln_nchw(self.shortcut_conv(x), self.shortcut_ln)
      else:
        res = x
      return F.silu(h + res)

  class _TorchWhisperEncLayer(nn.Module):

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
      super().__init__()
      self.num_heads = num_heads
      self.head_dim = d_model // num_heads
      self.self_attn_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
      self.q_proj = nn.Linear(d_model, d_model, bias=True)
      self.k_proj = nn.Linear(d_model, d_model, bias=False)
      self.v_proj = nn.Linear(d_model, d_model, bias=True)
      self.out_proj = nn.Linear(d_model, d_model, bias=True)
      self.final_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
      self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
      self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      bsz, t_len, dim = x.shape
      scale = 1.0 / math.sqrt(float(self.head_dim))
      res = x
      h = self.self_attn_layer_norm(x)
      q = self.q_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      k = self.k_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      v = self.v_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
      logits = torch.einsum("bthd,bshd->bhts", q, k) * scale
      probs = F.softmax(logits, dim=-1)
      ctx = torch.einsum("bhts,bshd->bthd", probs, v).reshape(bsz, t_len, dim)
      x = res + self.out_proj(ctx)
      res = x
      h = self.final_layer_norm(x)
      h = self.fc2(F.gelu(self.fc1(h), approximate="none"))
      return res + h

  class _TorchWhisperAudioEncoder(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        num_layers: int = 4,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        max_source_positions: int = 1500,
    ) -> None:
      super().__init__()
      self.max_source_positions = max_source_positions
      self.conv1 = nn.Conv1d(80, d_model, kernel_size=3, stride=1, padding=1)
      self.conv2 = nn.Conv1d(
          d_model, d_model, kernel_size=3, stride=2, padding=1
      )
      self.embed_positions = nn.Parameter(
          torch.zeros(max_source_positions, d_model)
      )
      self.layers = nn.ModuleList([
          _TorchWhisperEncLayer(d_model, num_heads, ffn_dim)
          for _ in range(num_layers)
      ])
      self.layer_norm = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
      h = F.gelu(self.conv1(log_mel.transpose(1, 2)), approximate="none")
      h = F.gelu(self.conv2(h), approximate="none").transpose(1, 2)
      t_len = h.shape[1]
      pos_idx = torch.arange(t_len, device=h.device) % self.max_source_positions
      h = h + self.embed_positions[pos_idx].unsqueeze(0)
      for layer in self.layers:
        h = layer(h)
      return self.layer_norm(h)

  class _SincNetBiLSTMCore(nn.Module):

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
      super().__init__()
      self.sinc_conv = _TorchSincConv1d(
          out_channels=cfg.sincnet_out_channels,
          kernel_size=cfg.sincnet_kernel_size,
          stride=10,
          sample_rate=cfg.sample_rate,
      )
      self.sinc_ln0 = nn.LayerNorm(cfg.sincnet_out_channels, eps=1e-5)
      self.sinc_conv1 = nn.Conv1d(
          cfg.sincnet_out_channels,
          cfg.sincnet_hidden_channels,
          kernel_size=5,
          padding=2,
      )
      self.sinc_ln1 = nn.LayerNorm(cfg.sincnet_hidden_channels, eps=1e-5)
      self.sinc_conv2 = nn.Conv1d(
          cfg.sincnet_hidden_channels,
          cfg.sincnet_hidden_channels,
          kernel_size=5,
          padding=2,
      )
      self.sinc_ln2 = nn.LayerNorm(cfg.sincnet_hidden_channels, eps=1e-5)
      self.bilstm_layers = nn.ModuleList()
      in_dim = cfg.sincnet_hidden_channels
      for _ in range(cfg.lstm_layers):
        self.bilstm_layers.append(
            nn.LSTM(
                in_dim,
                cfg.lstm_hidden,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
        )
        in_dim = 2 * cfg.lstm_hidden
      self.mlp_fc1 = nn.Linear(in_dim, cfg.mlp_hidden_dim)
      self.mlp_fc2 = nn.Linear(cfg.mlp_hidden_dim, cfg.mlp_hidden_dim)
      self.powerset_proj = nn.Linear(cfg.mlp_hidden_dim, cfg.num_classes)
      self.scd_proj = nn.Linear(cfg.mlp_hidden_dim, 1)

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
      del cache
      rms = torch.sqrt(
          torch.mean(waveform * waveform, dim=-1, keepdim=True) + 1e-8
      )
      x = (waveform / rms).unsqueeze(1)
      h = F.max_pool1d(torch.abs(self.sinc_conv(x)), 4, stride=4)
      h = F.leaky_relu(self.sinc_ln0(h.transpose(1, 2)), 0.01).transpose(1, 2)
      h = F.max_pool1d(self.sinc_conv1(h), 4, stride=4)
      h = F.leaky_relu(self.sinc_ln1(h.transpose(1, 2)), 0.01).transpose(1, 2)
      h = F.max_pool1d(self.sinc_conv2(h), 2, stride=2)
      h = F.leaky_relu(self.sinc_ln2(h.transpose(1, 2)), 0.01)
      for lstm in self.bilstm_layers:
        h, _ = lstm(h)
      h = F.leaky_relu(self.mlp_fc1(h), 0.01)
      h = F.leaky_relu(self.mlp_fc2(h), 0.01)
      ps_lp = F.log_softmax(self.powerset_proj(h), dim=-1)
      scd_lg = self.scd_proj(h).squeeze(-1)
      return ps_lp, scd_lg, None

  class _FbankConformerCore(nn.Module):

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
      super().__init__()
      self.causal = bool(cfg.causal)
      self.fbank = _TorchLogMelFbank(
          sample_rate=cfg.sample_rate,
          n_fft=cfg.n_fft,
          win_length=cfg.win_length,
          hop_length=cfg.hop_length,
          n_mels=cfg.n_mels,
          fmin=cfg.fmin,
          fmax=cfg.fmax,
          eps=cfg.eps,
          causal=self.causal,
      )
      self.subsampling = _TorchConv2dSubsampling2x(
          d_model=cfg.d_model,
          channels=cfg.subsampling_channels,
          n_mels=cfg.n_mels,
          causal=self.causal,
      )
      self.blocks = nn.ModuleList([
          _TorchConformerBlock(
              d_model=cfg.d_model,
              num_heads=cfg.num_heads,
              conv_kernel_size=cfg.conv_kernel_size,
              ffn_expansion=cfg.ffn_mult,
              causal=self.causal,
              max_cache_frames=cfg.max_cache_frames,
          )
          for _ in range(cfg.num_layers)
      ])
      self.head = _TorchPowersetSCDHead(
          in_dim=cfg.d_model,
          hidden_dim=cfg.head_hidden_dim,
          num_classes=cfg.num_classes,
      )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
      wav_c = None if cache is None else cache.get("wav")
      sub_c = None if cache is None else cache.get("sub")
      blk_cs = None if cache is None else cache.get("blocks")
      fb, next_wav = self.fbank(waveform, wav_cache=wav_c)
      h, next_sub = self.subsampling(fb, cache=sub_c)
      next_blocks: Dict[str, Any] = {}
      for idx, blk in enumerate(self.blocks):
        b_c = None if blk_cs is None else blk_cs.get(f"block_{idx}")
        h, next_b = blk(h, cache=b_c)
        if self.causal:
          next_blocks[f"block_{idx}"] = next_b
      ps_lp, scd_lg = self.head(h)
      next_cache = (
          {"wav": next_wav, "sub": next_sub, "blocks": next_blocks}
          if self.causal
          else None
      )
      return ps_lp, scd_lg, next_cache

  class _ERes2ConformerCore(nn.Module):

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
      super().__init__()
      channels = list(cfg.eres2_channels)
      num_blocks = list(cfg.eres2_num_blocks)
      stage_strides = [(1, 2), (2, 2), (1, 2)]
      self.fbank = _TorchLogMelFbank(
          sample_rate=cfg.sample_rate,
          n_fft=cfg.n_fft,
          win_length=cfg.win_length,
          hop_length=cfg.hop_length,
          n_mels=cfg.n_mels,
          fmin=cfg.fmin,
          fmax=cfg.fmax,
          eps=cfg.eps,
          causal=False,
      )
      self.stem_conv = nn.Conv2d(1, channels[0], (3, 3), padding=1, bias=False)
      self.stem_ln = nn.LayerNorm(channels[0], eps=1e-5)
      self.stages = nn.ModuleList()
      in_ch = channels[0]
      for ch, n_blk, st in zip(channels, num_blocks, stage_strides):
        s_blks = nn.ModuleList()
        for b_idx in range(n_blk):
          s_blks.append(
              _TorchSERes2Block2D(
                  in_channels=in_ch,
                  channels=ch,
                  stride=st if b_idx == 0 else (1, 1),
                  scale=cfg.eres2_scale,
                  se_reduction=cfg.eres2_se_reduction,
              )
          )
          in_ch = ch
        self.stages.append(s_blks)
      self.mfa_s1_align = nn.Conv2d(
          channels[1], channels[1], (3, 3), stride=(1, 2), padding=1, bias=False
      )
      self.mfa_s1_ln = nn.LayerNorm(channels[1], eps=1e-5)
      f_final = cfg.n_mels // 8
      self.mfa_proj = nn.Linear(
          f_final * (channels[1] + channels[2]), cfg.d_model
      )
      self.mfa_ln = nn.LayerNorm(cfg.d_model, eps=1e-5)
      self.blocks = nn.ModuleList([
          _TorchConformerBlock(
              d_model=cfg.d_model,
              num_heads=cfg.num_heads,
              conv_kernel_size=cfg.conv_kernel_size,
              ffn_expansion=cfg.ffn_mult,
              causal=False,
          )
          for _ in range(cfg.num_layers)
      ])
      self.head = _TorchPowersetSCDHead(
          in_dim=cfg.d_model,
          hidden_dim=cfg.head_hidden_dim,
          num_classes=cfg.num_classes,
      )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
      del cache
      bsz = waveform.shape[0]
      fb, _ = self.fbank(waveform)
      h = fb.unsqueeze(1)
      h = F.silu(
          self.stem_ln(self.stem_conv(h).permute(0, 2, 3, 1)).permute(
              0, 3, 1, 2
          )
      )
      stage_outs: List[torch.Tensor] = []
      for stage in self.stages:
        for blk in stage:
          h = blk(h)
        stage_outs.append(h)
      s1 = self.mfa_s1_align(stage_outs[1])
      s1 = F.silu(self.mfa_s1_ln(s1.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
      fused = torch.cat([s1, stage_outs[2]], dim=1).permute(0, 2, 3, 1)
      t_out = fused.shape[1]
      h_seq = self.mfa_ln(self.mfa_proj(fused.reshape(bsz, t_out, -1)))
      for blk in self.blocks:
        h_seq, _ = blk(h_seq)
      ps_lp, scd_lg = self.head(h_seq)
      return ps_lp, scd_lg, None

  class _WhisperEncPowersetCore(nn.Module):

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
      super().__init__()
      self.whisper_fbank = _TorchWhisperLogMelFbank(
          sample_rate=cfg.sample_rate,
          n_fft=400,
          win_length=400,
          hop_length=160,
          n_mels=80,
      )
      self.whisper_encoder = _TorchWhisperAudioEncoder(
          d_model=cfg.whisper_d_model,
          num_layers=cfg.whisper_encoder_layers,
          num_heads=cfg.whisper_encoder_heads,
          ffn_dim=cfg.whisper_encoder_ffn_dim,
          max_source_positions=cfg.whisper_max_source_positions,
      )
      self.enc_proj = nn.Linear(cfg.whisper_d_model, cfg.whisper_head_dim)
      self.enc_proj_ln = nn.LayerNorm(cfg.whisper_head_dim, eps=1e-5)
      self.head_blocks = nn.ModuleList([
          _TorchConformerBlock(
              d_model=cfg.whisper_head_dim,
              num_heads=cfg.num_heads,
              conv_kernel_size=cfg.conv_kernel_size,
              ffn_expansion=cfg.ffn_mult,
              causal=False,
          )
          for _ in range(cfg.whisper_head_layers)
      ])
      self.head = _TorchPowersetSCDHead(
          in_dim=cfg.whisper_head_dim,
          hidden_dim=cfg.head_hidden_dim,
          num_classes=cfg.num_classes,
      )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
      del cache
      log_mel = self.whisper_fbank(waveform)
      enc_h = self.whisper_encoder(log_mel)
      h = self.enc_proj_ln(self.enc_proj(enc_h))
      for blk in self.head_blocks:
        h, _ = blk(h)
      ps_lp, scd_lg = self.head(h)
      return ps_lp, scd_lg, None

  def _build_core_module(cfg: FlaxSegmentConfig) -> nn.Module:
    arch = cfg.architecture
    if arch == "sincnet_bilstm":
      return _SincNetBiLSTMCore(cfg)
    if arch in (
        "fbank_conformer_small",
        "fbank_conformer_base",
        "fbank_conformer_causal",
    ):
      return _FbankConformerCore(cfg)
    if arch == "eres2_conformer_seg":
      return _ERes2ConformerCore(cfg)
    if arch == "whisper_enc_powerset":
      return _WhisperEncPowersetCore(cfg)
    raise ValueError(f"Unknown FlaxSegment architecture: {arch!r}")

  class FlaxSegmentModel(nn.Module):
    """Pure-PyTorch FlaxSegment powerset + SCD speaker segmentation model.

    Bit-exact mirror of all 6 FlaxSegment architectures with zero JAX
    dependency. Loads ``config.json`` + ``model.safetensors`` directly from
    FlaxSegment exports (or dispatches to ``FlaxSegmentONNX`` for ONNX).
    """

    is_flaxsegment_model: bool = True

    def __init__(self, config: Optional[FlaxSegmentConfig] = None):
      super().__init__()
      self.config = config or FlaxSegmentConfig()
      self.architecture = self.config.architecture
      self.num_classes = int(self.config.num_classes)
      self.causal = bool(self.config.causal)
      self.frame_rate_hz = float(self.config.frame_rate_hz)
      self.core = _build_core_module(self.config)
      self.register_buffer(
          "powerset_mapping",
          torch.from_numpy(_POWERSET_MAPPING_NP.copy()),
          persistent=False,
      )

    def init_stream_state(
        self, batch_size: int = 1
    ) -> Optional[Dict[str, Any]]:
      """Allocates zero-initialized PyTorch streaming cache for causal runs."""
      cfg = self.config
      if not cfg.causal or cfg.architecture != "fbank_conformer_causal":
        return None
      dev = self.powerset_mapping.device
      head_dim = cfg.d_model // cfg.num_heads
      pad_wav = cfg.win_length - cfg.hop_length
      f_mid = cfg.n_mels // 2
      blocks: Dict[str, Any] = {}
      for idx in range(cfg.num_layers):
        blocks[f"block_{idx}"] = {
            "attn": {
                "k": torch.zeros(
                    (batch_size, cfg.max_cache_frames, cfg.num_heads, head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                "v": torch.zeros(
                    (batch_size, cfg.max_cache_frames, cfg.num_heads, head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                "valid_len": torch.zeros(
                    (batch_size,), dtype=torch.int32, device=dev
                ),
            },
            "conv": torch.zeros(
                (batch_size, cfg.conv_kernel_size - 1, cfg.d_model),
                dtype=torch.float32,
                device=dev,
            ),
        }
      return {
          "wav": torch.zeros((batch_size, pad_wav), device=dev),
          "sub": {
              "conv1": torch.zeros((batch_size, 1, 1, cfg.n_mels), device=dev),
              "conv2": torch.zeros(
                  (batch_size, cfg.subsampling_channels, 2, f_mid), device=dev
              ),
          },
          "blocks": blocks,
      }

    def _pad_tensor_to_stride(
        self, waveforms: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
      wav = waveforms.float()
      if wav.ndim == 1:
        wav = wav.unsqueeze(0)
      elif wav.ndim == 3 and wav.shape[1] == 1:
        wav = wav.squeeze(1)
      orig_len = int(wav.shape[1])
      stride = int(self.config.frame_stride_samples)
      pad = stride if orig_len == 0 else ((-orig_len) % stride)
      if pad > 0:
        wav = F.pad(wav, (0, pad))
      return wav, orig_len

    def predict_chunk(
        self,
        waveform: Union[np.ndarray, torch.Tensor],
        state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
      """Runs chunk inference matching ``FlaxSegment.TorchSegmenter``."""
      is_1d = waveform.ndim == 1
      dev = self.powerset_mapping.device
      if isinstance(waveform, torch.Tensor):
        wav_t = waveform.to(device=dev, dtype=torch.float32)
      else:
        wav_t = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).to(dev)
      wav_pad, orig_len = self._pad_tensor_to_stride(wav_t)
      stride = int(self.config.frame_stride_samples)
      expected_f = max(1, orig_len // stride)
      with torch.no_grad():
        ps_lp, scd_lg, next_state = self.core(wav_pad, cache=state)
      if orig_len % stride == 0 and orig_len > 0:
        ps_lp = ps_lp[:, :expected_f, :]
        scd_lg = scd_lg[:, :expected_f]
      ps_np = ps_lp.cpu().numpy()
      scd_np = scd_lg.cpu().numpy()
      if is_1d:
        return ps_np[0], scd_np[0], next_state
      return ps_np, scd_np, next_state

    def forward_streaming(
        self,
        waveforms: torch.Tensor,
        state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
      """Stateful causal forward returning ``(log_probs, scd, next_state)``."""
      wav_pad, orig_len = self._pad_tensor_to_stride(waveforms)
      stride = int(self.config.frame_stride_samples)
      expected_f = max(1, orig_len // stride)
      ps_lp, scd_lg, next_state = self.core(wav_pad, cache=state)
      if orig_len % stride == 0 and orig_len > 0:
        ps_lp = ps_lp[:, :expected_f, :]
        scd_lg = scd_lg[:, :expected_f]
      return ps_lp, scd_lg, next_state

    def forward_with_scd(
        self,
        waveforms: torch.Tensor,
        cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
      """Returns ``(powerset_log_probs [B,T,7], scd_logits [B,T])``."""
      wav_pad, orig_len = self._pad_tensor_to_stride(waveforms)
      stride = int(self.config.frame_stride_samples)
      expected_f = max(1, orig_len // stride)
      ps_lp, scd_lg, _ = self.core(wav_pad, cache=cache)
      if orig_len % stride == 0 and orig_len > 0:
        ps_lp = ps_lp[:, :expected_f, :]
        scd_lg = scd_lg[:, :expected_f]
      return ps_lp, scd_lg

    def forward(
        self,
        waveforms: torch.Tensor,
        return_scd: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
      """Computes ``(B, T, 7)`` powerset log-probs (and optional SCD logits)."""
      ps_lp, scd_lg = self.forward_with_scd(waveforms)
      if return_scd:
        return ps_lp, scd_lg
      return ps_lp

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
      """Saves FlaxSegment ``config.json`` and ``model.safetensors``."""
      from safetensors.torch import save_file

      os.makedirs(output_dir, exist_ok=True)
      cfg_path = os.path.join(output_dir, "config.json")
      with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(self.config.to_dict(), fh, indent=2)
      sd = {
          k: v.detach().cpu().contiguous()
          for k, v in self.core.state_dict().items()
      }
      save_file(sd, os.path.join(output_dir, "model.safetensors"))
      return output_dir

    @classmethod
    def _adapt_state_dict(
        cls,
        raw: Dict[str, np.ndarray],
        target_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
      """Adapts FlaxSegment safetensors (or Flax keys) to ``core`` keys."""
      adapted: Dict[str, torch.Tensor] = {}
      for raw_k, arr in raw.items():
        k = raw_k[5:] if raw_k.startswith("core.") else raw_k
        if k in target_sd:
          adapted[k] = torch.from_numpy(
              np.ascontiguousarray(arr, dtype=np.float32)
          )
          continue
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
      return adapted

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str = DEFAULT_FLAXSEGMENT_MODEL,
        device: str = "cpu",
        backend: str = "auto",
        quantized: bool = False,
    ) -> Union["FlaxSegmentModel", "FlaxSegmentONNX"]:
      """Loads FlaxSegment from local dir, ONNX path, or HF Hub."""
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
        has_onnx = any(
            os.path.isfile(os.path.join(resolved, fn))
            for fn in _ONNX_FILENAMES
        )
        if b_mode == "onnx" or (
            b_mode == "auto" and not os.path.isfile(st_path) and has_onnx
        ):
          return FlaxSegmentONNX.from_pretrained(resolved, quantized=quantized)
        with open(cfg_path, "r", encoding="utf-8") as fh:
          cfg_dict = json.load(fh)
        raw_tensors = _read_safetensors_np(st_path)
      else:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=resolved, filename="config.json")
        if b_mode == "onnx":
          return FlaxSegmentONNX.from_pretrained(resolved, quantized=quantized)
        st_path = hf_hub_download(
            repo_id=resolved, filename="model.safetensors"
        )
        with open(cfg_path, "r", encoding="utf-8") as fh:
          cfg_dict = json.load(fh)
        raw_tensors = _read_safetensors_np(st_path)

      cfg = FlaxSegmentConfig.from_dict(cfg_dict)
      model = cls(cfg)
      adapted = cls._adapt_state_dict(raw_tensors, model.core.state_dict())
      missing, unexpected = model.core.load_state_dict(adapted, strict=False)
      if unexpected:
        raise ValueError(
            f"Unexpected FlaxSegment tensors ({len(unexpected)}): "
            f"{unexpected[:8]}"
        )
      if missing:
        raise ValueError(
            f"Missing FlaxSegment tensors ({len(missing)}): {missing[:8]}"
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
        quantized: bool = False,
    ) -> "FlaxSegmentONNX":
      return FlaxSegmentONNX.from_pretrained(repo_or_path, quantized=quantized)


class FlaxSegmentONNX:
  """Zero-PyTorch, zero-JAX ONNX Runtime runner for exported FlaxSegment.

  Supports both offline dynamic-length ONNX models (``waveform`` ->
  ``powerset_log_probs``, ``scd_logits``) and stateful causal streaming ONNX
  models (``waveform`` + ``state_in_*`` -> outputs + ``state_out_*``), and
  recognizes ``model_fp32.onnx``, ``model_int8.onnx``, and ``model.onnx``.
  """

  is_flaxsegment_model: bool = True
  is_onnx_runner: bool = True

  def __init__(
      self,
      onnx_path: str,
      config: Optional[FlaxSegmentConfig] = None,
      providers: Optional[Sequence[str]] = None,
      intra_op_num_threads: int = 2,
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
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
    sess_opts.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
        self.onnx_path, sess_options=sess_opts, providers=list(providers)
    )
    self.input_specs = {i.name: i for i in self.session.get_inputs()}
    self.output_names = [o.name for o in self.session.get_outputs()]
    self.state_input_names = sorted(
        n for n in self.input_specs if n.startswith("state_in_")
    )
    self.state_output_names = sorted(
        n for n in self.output_names if n.startswith("state_out_")
    )
    self.is_stateful = len(self.state_input_names) > 0
    non_state_in = [
        i.name
        for i in self.session.get_inputs()
        if not i.name.startswith("state_in_")
    ]
    self.input_name = non_state_in[0] if non_state_in else "waveform"

  def init_stream_state(self, batch_size: int = 1) -> Dict[str, np.ndarray]:
    """Allocates zero-initialized ONNX state tensors for causal streaming."""
    state: Dict[str, np.ndarray] = {}
    for name in self.state_input_names:
      spec = self.input_specs[name]
      shape = [
          batch_size if (d is None or isinstance(d, str)) else int(d)
          for d in spec.shape
      ]
      dtype = np.int32 if "int32" in str(spec.type) else np.float32
      state[name] = np.zeros(tuple(shape), dtype=dtype)
    return state

  def predict_chunk(
      self,
      waveform: Union[np.ndarray, Any],
      state: Optional[Dict[str, np.ndarray]] = None,
  ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Runs ONNX inference returning ``(log_probs, scd_logits, next_state)``."""
    if torch is not None and isinstance(waveform, torch.Tensor):
      arr = waveform.detach().cpu().numpy().astype(np.float32)
    else:
      arr = np.asarray(waveform, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
      arr = arr[None, :]
    elif arr.ndim == 3 and arr.shape[1] == 1:
      arr = arr[:, 0, :]

    stride = int(self.config.frame_stride_samples)
    padded, orig_len = _pad_waveform_to_stride_np(arr, stride)
    expected_f = max(1, orig_len // stride)
    bsz = padded.shape[0]

    # Stateful causal ONNX models are exported with batch_size=1; when a
    # multi-chunk batch arrives without explicit state, evaluate per row.
    if self.is_stateful and bsz > 1 and state is None:
      ps_list: List[np.ndarray] = []
      scd_list: List[np.ndarray] = []
      for i in range(bsz):
        ps_i, scd_i, _ = self.predict_chunk(arr[i:i + 1], state=None)
        ps_list.append(ps_i)
        scd_list.append(scd_i)
      return (
          np.concatenate(ps_list, axis=0),
          np.concatenate(scd_list, axis=0),
          None,
      )

    feeds: Dict[str, np.ndarray] = {
        self.input_name: padded.astype(np.float32)
    }
    if self.is_stateful:
      cur_state = (
          self.init_stream_state(batch_size=bsz) if state is None else state
      )
      for name in self.state_input_names:
        feeds[name] = cur_state[name]

    raw_outs = self.session.run(self.output_names, feeds)
    out_map = dict(zip(self.output_names, raw_outs))
    if "powerset_log_probs" in out_map:
      ps_lp = np.asarray(out_map["powerset_log_probs"], dtype=np.float32)
    else:
      ps_lp = np.asarray(raw_outs[0], dtype=np.float32)
    if "scd_logits" in out_map:
      scd_lg = np.asarray(out_map["scd_logits"], dtype=np.float32)
    elif len(raw_outs) >= 2:
      scd_lg = np.asarray(raw_outs[1], dtype=np.float32)
    else:
      scd_lg = np.zeros((ps_lp.shape[0], ps_lp.shape[1]), dtype=np.float32)
    if scd_lg.ndim == 3 and scd_lg.shape[-1] == 1:
      scd_lg = scd_lg[..., 0]

    if orig_len % stride == 0 and orig_len > 0:
      ps_lp = ps_lp[:, :expected_f, :]
      scd_lg = scd_lg[:, :expected_f]

    next_state: Optional[Dict[str, np.ndarray]] = None
    if self.is_stateful:
      next_state = {
          in_n: out_map[out_n]
          for in_n, out_n in zip(
              self.state_input_names, self.state_output_names
          )
      }
    if squeeze:
      return ps_lp[0], scd_lg[0], next_state
    return ps_lp, scd_lg, next_state

  def forward_with_scd(
      self, waveforms: Union[np.ndarray, Any]
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Runs ONNX inference -> ``(log_probs [B,T,7], scd_logits [B,T])``."""
    ps_lp, scd_lg, _ = self.predict_chunk(waveforms, state=None)
    if ps_lp.ndim == 2:
      ps_lp = ps_lp[None, :, :]
      scd_lg = scd_lg[None, :]
    return ps_lp, scd_lg

  def __call__(
      self,
      waveforms: Union[np.ndarray, Any],
      return_scd: bool = False,
  ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    ps_lp, scd_lg = self.forward_with_scd(waveforms)
    if return_scd:
      return ps_lp, scd_lg
    return ps_lp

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
      quantized: bool = False,
      providers: Optional[Sequence[str]] = None,
      intra_op_num_threads: int = 2,
  ) -> "FlaxSegmentONNX":
    """Loads ``model_fp32.onnx`` / ``model_int8.onnx`` / ``model.onnx``."""
    spec = str(repo_or_path)
    cfg = FlaxSegmentConfig()
    pref_order = (
        ("model_int8.onnx", "model_fp32.onnx", "model.onnx")
        if quantized
        else ("model_fp32.onnx", "model.onnx", "model_int8.onnx")
    )

    if os.path.isfile(spec) and spec.endswith(".onnx"):
      onnx_path = spec
      cfg_cand = os.path.join(os.path.dirname(spec), "config.json")
      if os.path.isfile(cfg_cand):
        with open(cfg_cand, "r", encoding="utf-8") as fh:
          cfg = FlaxSegmentConfig.from_dict(json.load(fh))
      return cls(
          onnx_path,
          config=cfg,
          providers=providers,
          intra_op_num_threads=intra_op_num_threads,
      )

    if os.path.isdir(spec):
      cfg_cand = os.path.join(spec, "config.json")
      if os.path.isfile(cfg_cand):
        with open(cfg_cand, "r", encoding="utf-8") as fh:
          cfg = FlaxSegmentConfig.from_dict(json.load(fh))
      onnx_path = ""
      for fn in pref_order:
        cand = os.path.join(spec, fn)
        if os.path.isfile(cand):
          onnx_path = cand
          break
      if not onnx_path:
        raise FileNotFoundError(
            f"No ONNX model ({', '.join(pref_order)}) found in '{spec}'."
        )
      return cls(
          onnx_path,
          config=cfg,
          providers=providers,
          intra_op_num_threads=intra_op_num_threads,
      )

    from huggingface_hub import hf_hub_download

    try:
      cfg_path = hf_hub_download(repo_id=spec, filename="config.json")
      with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = FlaxSegmentConfig.from_dict(json.load(fh))
    except Exception:
      pass
    onnx_path = ""
    last_exc: Optional[Exception] = None
    for fn in pref_order:
      try:
        onnx_path = hf_hub_download(repo_id=spec, filename=fn)
        break
      except Exception as exc:
        last_exc = exc
        continue
    if not onnx_path:
      raise FileNotFoundError(
          f"Could not download ONNX model from '{spec}' ({last_exc})."
      )
    return cls(
        onnx_path,
        config=cfg,
        providers=providers,
        intra_op_num_threads=intra_op_num_threads,
    )
