"""Comprehensive unit tests for Diarizers v2.0.0 Apache-2.0 upgrades."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from unittest import mock

import numpy as np

import diarizers
from diarizers import cli
from diarizers import configs
from diarizers import diarization
from diarizers import flaxsegment_backend
from diarizers import llm
from diarizers import pipeline
from diarizers import scd_loss
from diarizers import spectral
from diarizers import streaming
from diarizers import turn_to_diarize
from diarizers import types


def _make_two_speaker_wave(
    sr: int = 16000,
    seg_sec: float = 5.0,
    n_turns: int = 4,
) -> np.ndarray:
  """Synthesizes deterministic alternating low/high-pitch speaker waveform."""
  chunks = []
  n_seg = int(round(seg_sec * sr))
  t = np.arange(n_seg, dtype=np.float32) / float(sr)
  for idx in range(n_turns):
    freq = 220.0 if idx % 2 == 0 else 880.0
    chunks.append(0.35 * np.sin(2.0 * np.pi * freq * t))
  return np.concatenate(chunks, axis=0).astype(np.float32)


class _PitchMockEncoder:
  """Deterministic encoder separating low-pitch vs high-pitch fbank tracks."""

  is_mock = True

  def __call__(self, batch: np.ndarray) -> np.ndarray:
    arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim == 2:
      arr = arr[None, :, :]
    out = np.zeros((arr.shape[0], 16), dtype=np.float32)
    for idx in range(arr.shape[0]):
      low_e = float(np.mean(arr[idx, :, :20]))
      high_e = float(np.mean(arr[idx, :, 20:]))
      if low_e >= high_e:
        out[idx, 0] = 1.0
        out[idx, 1] = 0.05
      else:
        out[idx, 2] = 1.0
        out[idx, 3] = 0.05
    return out


class _Fake500FrameSegMod:
  """50 Hz (500 frames / 10s) powerset + SCD mock matching FlaxSegment."""

  is_flaxsegment_model = True
  frame_rate_hz = 50.0

  def forward_with_scd(self, wavs: object):
    import torch

    bsz = int(wavs.shape[0])
    n_frames = 500
    logits = torch.full((bsz, n_frames, 7), -10.0)
    scd = torch.full((bsz, n_frames), -6.0)
    # First half speaker 0 (class 1), second half speaker 1 (class 2)
    logits[:, :250, 1] = 6.0
    logits[:, 250:, 2] = 6.0
    scd[:, 248:253] = 5.0
    log_probs = torch.log_softmax(logits, dim=-1)
    return log_probs, scd

  def __call__(self, wavs: object):
    lp, _ = self.forward_with_scd(wavs)
    return lp

  def to_multilabel(self, lp: object, soft: bool = True):
    import torch

    probs = torch.exp(lp)
    mapping = torch.from_numpy(
        flaxsegment_backend._POWERSET_MAPPING_NP.copy()
    ).to(probs.device)
    return torch.matmul(probs, mapping)


class TestFlaxSegmentBackend(unittest.TestCase):
  """Tests FlaxSegment architectures, causality, safetensors, ONNX, & parity."""

  def test_all_six_architectures_50hz_and_causality(self) -> None:
    if flaxsegment_backend.torch is None:
      self.skipTest("PyTorch not installed")
    import torch

    wav_10s = torch.randn(1, 160000)
    self.assertEqual(len(flaxsegment_backend.FLAXSEGMENT_ARCHITECTURES), 6)
    for arch in flaxsegment_backend.FLAXSEGMENT_ARCHITECTURES:
      # Use compact dims for fast CPU testing while preserving exact shapes.
      overrides = {
          "num_layers": 1,
          "d_model": 32,
          "num_heads": 2,
          "head_hidden_dim": 32,
      }
      if arch == "sincnet_bilstm":
        overrides = {
            "lstm_hidden": 16,
            "lstm_layers": 1,
            "mlp_hidden_dim": 32,
        }
      elif arch == "eres2_conformer_seg":
        overrides.update(
            eres2_channels=(8, 16, 24),
            eres2_num_blocks=(1, 1, 1),
            eres2_scale=4,
            eres2_se_reduction=2,
        )
      elif arch == "whisper_enc_powerset":
        overrides.update(
            whisper_d_model=32,
            whisper_encoder_layers=1,
            whisper_encoder_heads=2,
            whisper_encoder_ffn_dim=64,
            whisper_head_layers=1,
            whisper_head_dim=32,
        )
      else:
        overrides["stem_channels"] = 8

      cfg = flaxsegment_backend.FlaxSegmentConfig.for_architecture(
          arch, **overrides
      )
      model = flaxsegment_backend.FlaxSegmentModel(cfg)
      model.eval()
      with torch.no_grad():
        lp, scd = model.forward_with_scd(wav_10s)
        ml = model.to_multilabel(lp, soft=True)

      self.assertEqual(tuple(lp.shape), (1, 500, 7), msg=f"arch={arch}")
      self.assertEqual(tuple(scd.shape), (1, 500), msg=f"arch={arch}")
      self.assertEqual(tuple(ml.shape), (1, 500, 3), msg=f"arch={arch}")
      prob_sums = torch.exp(lp).sum(dim=-1)
      self.assertTrue(
          torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-4)
      )

    # Strict causality + stateful streaming proof for fbank_conformer_causal:
    # Perturbing audio at t >= 2.0s must not change frames at t < 1.9s (idx<95)
    causal_cfg = flaxsegment_backend.FlaxSegmentConfig.for_architecture(
        "fbank_conformer_causal",
        num_layers=2,
        d_model=32,
        num_heads=2,
        head_hidden_dim=32,
        stem_channels=8,
        conv_kernel_size=7,
    )
    causal_model = flaxsegment_backend.FlaxSegmentModel(causal_cfg)
    causal_model.eval()
    wav_a = torch.randn(1, 64000)  # 4.0s -> 200 frames
    wav_b = wav_a.clone()
    wav_b[:, 32000:] = torch.randn(1, 32000) * 5.0  # Perturb t >= 2.0s
    with torch.no_grad():
      lp_a, scd_a = causal_model.forward_with_scd(wav_a)
      lp_b, scd_b = causal_model.forward_with_scd(wav_b)
    max_diff_lp = float((lp_a[:, :95, :] - lp_b[:, :95, :]).abs().max())
    max_diff_scd = float((scd_a[:, :95] - scd_b[:, :95]).abs().max())
    self.assertLess(max_diff_lp, 1e-5)
    self.assertLess(max_diff_scd, 1e-5)
    # Future frames MUST differ when future input changes
    self.assertGreater(
        float((lp_a[:, 120:, :] - lp_b[:, 120:, :]).abs().max()), 1e-4
    )
    # Stateful chunk-by-chunk streaming must match full causal forward
    st = causal_model.init_stream_state(batch_size=1)
    stream_lps = []
    with torch.no_grad():
      for ci in range(4):
        ch = wav_a[:, ci * 16000:(ci + 1) * 16000]
        ch_lp, _, st = causal_model.forward_streaming(ch, state=st)
        stream_lps.append(ch_lp)
    cat_lp = torch.cat(stream_lps, dim=1)
    self.assertEqual(tuple(cat_lp.shape), tuple(lp_a.shape))
    self.assertLess(float((cat_lp - lp_a).abs().max()), 1e-4)

  def test_safetensors_roundtrip_flax_adapt_and_onnx_runner(self) -> None:
    if flaxsegment_backend.torch is None:
      self.skipTest("PyTorch not installed")
    import os
    import torch

    cfg = flaxsegment_backend.FlaxSegmentConfig.for_architecture(
        "fbank_conformer_small",
        num_layers=1,
        d_model=32,
        num_heads=2,
        head_hidden_dim=32,
        stem_channels=8,
    )
    model = flaxsegment_backend.FlaxSegmentModel(cfg)
    model.eval()
    wav = torch.randn(1, 32000)
    with torch.no_grad():
      ref_lp, ref_scd = model.forward_with_scd(wav)

    with tempfile.TemporaryDirectory() as tmpdir:
      model.save_pretrained(tmpdir)
      self.assertTrue(flaxsegment_backend.is_flaxsegment_model_id(tmpdir))
      reloaded = flaxsegment_backend.FlaxSegmentModel.from_pretrained(tmpdir)
      with torch.no_grad():
        got_lp, got_scd = reloaded.forward_with_scd(wav)
      self.assertTrue(torch.allclose(ref_lp, got_lp, atol=1e-6))
      self.assertTrue(torch.allclose(ref_scd, got_scd, atol=1e-6))

      # Also verify FlaxSegment's nested config.json schema parses identically
      nested_cfg = {
          "name": "fbank_conformer_small_nested",
          "audio": {"sample_rate": 16000, "frame_stride_samples": 320},
          "model": {
              "architecture": "fbank_conformer_small",
              "num_powerset_classes": 7,
              "d_model": 32,
              "num_layers": 1,
              "num_heads": 2,
              "subsampling_channels": 8,
              "head_hidden_dim": 32,
          },
      }
      with open(os.path.join(tmpdir, "config.json"), "w") as fh:
        json.dump(nested_cfg, fh)
      self.assertTrue(flaxsegment_backend.is_flaxsegment_model_id(tmpdir))
      reloaded_nested = flaxsegment_backend.FlaxSegmentModel.from_pretrained(
          tmpdir
      )
      with torch.no_grad():
        n_lp, n_scd = reloaded_nested.forward_with_scd(wav)
      self.assertTrue(torch.allclose(ref_lp, n_lp, atol=1e-6))
      self.assertTrue(torch.allclose(ref_scd, n_scd, atol=1e-6))

      # Verify automatic Flax->PyTorch state dict adaptation (.kernel, .scale)
      core_sd = model.core.state_dict()
      flax_raw = {}
      for k, v in core_sd.items():
        arr = v.detach().cpu().numpy()
        if k.endswith(".weight") and arr.ndim == 2:
          flax_raw[k[:-7] + ".kernel"] = arr.T
        elif k.endswith(".weight") and arr.ndim == 4:
          flax_raw[k[:-7] + ".kernel"] = np.transpose(arr, (2, 3, 1, 0))
        elif k.endswith(".weight") and arr.ndim == 3:
          flax_raw[k[:-7] + ".kernel"] = np.transpose(arr, (2, 1, 0))
        elif k.endswith(".weight") and arr.ndim == 1:
          flax_raw[k[:-7] + ".scale"] = arr
        else:
          flax_raw[k] = arr
      adapted = flaxsegment_backend.FlaxSegmentModel._adapt_state_dict(
          flax_raw, core_sd
      )
      self.assertEqual(len(adapted), len(core_sd))

    # Verify FlaxSegmentONNX runner contract + model_fp32.onnx discovery
    fake_lp = np.zeros((1, 500, 7), dtype=np.float32)
    fake_lp[:, :, 1] = 0.0
    fake_lp[:, :, 0] = -10.0
    fake_scd = np.full((1, 500), -6.0, dtype=np.float32)
    fake_scd[:, 250] = 6.0

    class _FakeIO:

      def __init__(self, name: str, shape=None, typ="tensor(float)"):
        self.name = name
        self.shape = shape or [1, 160000]
        self.type = typ

    class _FakeSession:

      def __init__(self, path: str, sess_options=None, providers=None):
        self.path = path
        self.sess_options = sess_options
        self.providers = providers

      def get_inputs(self):
        return [_FakeIO("waveform")]

      def get_outputs(self):
        return [_FakeIO("powerset_log_probs"), _FakeIO("scd_logits")]

      def run(self, out_names, feed):
        return [fake_lp, fake_scd]

    with mock.patch.dict("sys.modules", {"onnxruntime": mock.MagicMock()}):
      import sys

      ort_mod = sys.modules["onnxruntime"]
      ort_mod.get_available_providers.return_value = ["CPUExecutionProvider"]
      ort_mod.InferenceSession.side_effect = _FakeSession

      with tempfile.TemporaryDirectory() as onnx_dir:
        fp32_p = os.path.join(onnx_dir, "model_fp32.onnx")
        with open(fp32_p, "wb") as fh:
          fh.write(b"fake")
        self.assertTrue(flaxsegment_backend.is_flaxsegment_model_id(onnx_dir))
        runner = flaxsegment_backend.FlaxSegmentONNX.from_pretrained(onnx_dir)
        self.assertEqual(runner.onnx_path, fp32_p)
        lp_o, scd_o = runner(np.zeros((1, 160000), dtype=np.float32), True)
        self.assertEqual(lp_o.shape, (1, 500, 7))
        self.assertEqual(scd_o.shape, (1, 500))
        ml_o = runner.to_multilabel(lp_o, soft=True)
        self.assertEqual(ml_o.shape, (1, 500, 3))
        peaks = flaxsegment_backend.detect_scd_peaks(
            flaxsegment_backend.scd_logits_to_probs_np(scd_o[0]), frame_dt=0.02
        )
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0][0], 5.0, places=2)

  def test_powerset_ward_500_frame_flaxsegment_vs_589_frame_parity(
      self,
  ) -> None:
    if diarization.torch is None:
      self.skipTest("PyTorch not installed")
    import torch

    wav = _make_two_speaker_wave(sr=16000, seg_sec=5.0, n_turns=2)  # 10s

    class _RecordingTorchEnc(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        low_e = x[:, :, :20].mean(dim=(1, 2))
        high_e = x[:, :, 20:].mean(dim=(1, 2))
        out = torch.zeros((x.shape[0], 16), dtype=x.dtype, device=x.device)
        for i in range(x.shape[0]):
          if float(low_e[i]) >= float(high_e[i]):
            out[i, 0] = 1.0
          else:
            out[i, 1] = 1.0
        return out

    # 1. 500-frame 50 Hz FlaxSegment powerset_ward
    d_500 = diarization.ECAPASpectralDiarizer(
        preset=configs.UNIVERSAL_AUTO_PRESET,
        encoder=_RecordingTorchEnc(),
        segmentation_model=_Fake500FrameSegMod(),
    )
    turns_500 = d_500(wav, num_speakers=2)
    self.assertEqual(len(turns_500), 2)
    self.assertAlmostEqual(d_500.last_frame_dt, 0.04, places=4)
    self.assertIsNotNone(d_500.last_scd_probs)
    self.assertGreater(float(np.max(d_500.last_scd_probs)), 0.9)
    # Boundary should sit cleanly near 5.0s
    self.assertAlmostEqual(turns_500[0].end, 5.0, delta=0.35)
    self.assertNotEqual(turns_500[0].speaker, turns_500[1].speaker)

    # 2. 589-frame legacy PyanNet powerset_ward on identical audio
    class _Fake589SegMod:

      def __call__(self, wavs: torch.Tensor) -> torch.Tensor:
        bsz = int(wavs.shape[0])
        logits = torch.full((bsz, 589, 7), -10.0)
        logits[:, :295, 1] = 6.0
        logits[:, 295:, 2] = 6.0
        return torch.log_softmax(logits, dim=-1)

    d_589 = diarization.ECAPASpectralDiarizer(
        preset=configs.UNIVERSAL_AUTO_PRESET,
        encoder=_RecordingTorchEnc(),
        segmentation_model=_Fake589SegMod(),
    )
    turns_589 = d_589(wav, num_speakers=2)
    self.assertEqual(len(turns_589), 2)
    self.assertAlmostEqual(d_589.last_frame_dt, 10.0 / 295.0, places=4)
    self.assertAlmostEqual(turns_589[0].end, 5.0, delta=0.35)
    self.assertNotEqual(turns_589[0].speaker, turns_589[1].speaker)


class TestScdLoss(unittest.TestCase):
  """Tests ScdLoss token FA/FR weighting, gradients, MWER, and SCD metrics."""

  def test_scd_loss_gradients_fa_fr_weights_and_nbest_mwer(self) -> None:
    if scd_loss.torch is None:
      self.skipTest("PyTorch not installed")
    import torch

    scd_id = 5
    logits = torch.randn(2, 6, 10, requires_grad=True)
    labels = torch.tensor(
        [
            [1, 2, scd_id, 3, 4, -100],
            [2, scd_id, 1, 3, scd_id, 4],
        ],
        dtype=torch.long,
    )
    loss_fn = scd_loss.ScdLoss(
        scd_token_id=scd_id, fr_weight=3.0, fa_weight=1.5
    )
    comps = loss_fn(logits, labels, return_components=True)
    self.assertIn("loss", comps)
    self.assertIn("fr_loss", comps)
    self.assertIn("fa_loss", comps)
    self.assertIn("expected_risk_loss", comps)
    self.assertTrue(torch.isfinite(comps["loss"]))

    comps["loss"].backward()
    self.assertIsNotNone(logits.grad)
    self.assertTrue(torch.isfinite(logits.grad).all())
    # Ignored position (0, 5) must receive exact zero gradient
    self.assertAlmostEqual(float(logits.grad[0, 5].abs().max()), 0.0, places=7)
    # Non-ignored <st> position must receive non-zero gradient
    self.assertGreater(float(logits.grad[0, 2, scd_id].abs()), 1e-4)

    # Higher fr_weight must yield larger loss when <st> prob is low
    low_scd_logits = torch.zeros(1, 3, 10)
    low_scd_logits[:, :, 1] = 4.0
    lbl_scd = torch.tensor([[1, scd_id, 1]])
    loss_fr1 = scd_loss.ScdLoss(scd_id, fr_weight=1.0)(low_scd_logits, lbl_scd)
    loss_fr4 = scd_loss.ScdLoss(scd_id, fr_weight=4.0)(low_scd_logits, lbl_scd)
    self.assertGreater(float(loss_fr4), float(loss_fr1))

    # N-best MWER expected edit-distance risk pushes probability to clean hyp
    ref = [1, 2, scd_id, 3, 4]
    hyps = [
        [1, 2, scd_id, 3, 4],  # 0 risk
        [1, 2, 3, 4],  # 1 FR
        [1, scd_id, 2, scd_id, 3, scd_id, 4],  # 2 FA
    ]
    hyp_lp = torch.tensor([-1.0, -1.0, -1.0], requires_grad=True)
    mwer = loss_fn.compute_nbest_expected_risk(hyps, hyp_lp, ref)
    mwer.backward()
    # Gradient wrt best hyp (idx 0) should be negative (increase its log-prob)
    self.assertLess(float(hyp_lp.grad[0]), 0.0)
    # Gradient wrt worst hyp (idx 2) should be positive (decrease its log-prob)
    self.assertGreater(float(hyp_lp.grad[2]), 0.0)

    # Exact SCD metrics
    ref_toks = ["hello", "world", "<st>", "hi", "there", "<st>", "yes"]
    hyp_toks = ["hello", "world", "<st>", "hi", "there", "<st>", "yes"]
    m_perf = scd_loss.compute_scd_metrics(ref_toks, hyp_toks)
    self.assertAlmostEqual(m_perf["f1"], 1.0, places=6)
    self.assertAlmostEqual(m_perf["fa_rate"], 0.0, places=6)
    self.assertAlmostEqual(m_perf["fr_rate"], 0.0, places=6)

    hyp_miss = ["hello", "world", "<st>", "hi", "there", "yes"]
    m_miss = scd_loss.compute_scd_metrics(ref_toks, hyp_miss)
    self.assertAlmostEqual(m_miss["precision"], 1.0, places=6)
    self.assertAlmostEqual(m_miss["recall"], 0.5, places=6)

    # HF Trainer helper
    class _FakeWhisperOut:

      def __init__(self, x):
        self.logits = x

    def fake_model(**kw):
      return _FakeWhisperOut(torch.randn(1, 3, 10))
    hf_l, hf_out = scd_loss.compute_whisper_scd_loss(
        fake_model, {"labels": lbl_scd}, loss_fn, return_outputs=True
    )
    self.assertTrue(torch.isfinite(hf_l))
    self.assertEqual(tuple(hf_out.logits.shape), (1, 3, 10))


class TestTurnToDiarizeAndHybridSCD(unittest.TestCase):
  """Tests cannot-link spectral clustering, Whisper-SCD, T2D, & Hybrid-SCD."""

  def test_cannot_link_spectral_clustering(self) -> None:
    # Two acoustically very similar speakers alternating across 6 turns:
    # cosine similarity between turns is high (~0.97), which unconstrained
    # clustering can collapse, while cannot-link forces adjacent turns apart!
    rng = np.random.default_rng(7)
    base_a = np.array([1.0, 0.15, 0.0, 0.0], dtype=np.float32)
    base_b = np.array([1.0, -0.15, 0.0, 0.0], dtype=np.float32)
    embs = []
    for i in range(6):
      vec = (base_a if i % 2 == 0 else base_b) + rng.normal(0, 0.01, size=4)
      embs.append(vec)
    embs_arr = np.asarray(embs, dtype=np.float32)
    cannot_link = [(i, i + 1) for i in range(5)]

    cl = spectral.SpectralClusterer(min_clusters=2, max_clusters=2)
    labels = cl.predict(
        embs_arr, num_clusters=2, cannot_link_pairs=cannot_link
    )
    self.assertEqual(len(labels), 6)
    for i, j in cannot_link:
      self.assertNotEqual(int(labels[i]), int(labels[j]))
    # Even turns share speaker; odd turns share the other speaker
    self.assertEqual(int(labels[0]), int(labels[2]))
    self.assertEqual(int(labels[2]), int(labels[4]))
    self.assertEqual(int(labels[1]), int(labels[3]))
    self.assertEqual(int(labels[3]), int(labels[5]))

    # Verify spectralcluster>=1.1.0 farfield VBx, proba/top-k, and enrollment.
    centers = np.eye(3, 12, dtype=np.float32)
    embs3 = np.vstack([
        centers[0] + 0.04 * rng.normal(size=(20, 12)),
        centers[1] + 0.04 * rng.normal(size=(20, 12)),
        centers[2] + 0.04 * rng.normal(size=(20, 12)),
    ]).astype(np.float32)
    cl_ff = spectral.SpectralClusterer(
        min_clusters=1, max_clusters=6, preset="diarization_farfield"
    )
    proba = cl_ff.predict_proba(embs3)
    self.assertEqual(proba.shape, (60, 3))
    tl, tp = cl_ff.predict_top_k(embs3, top_k=2, min_prob=0.25)
    self.assertEqual(tl.shape, (60, 2))
    self.assertEqual(tp.shape, (60, 2))

    lbl_e, names = cl_ff.predict_with_enrollment(
        embs3,
        {"Alice": centers[0], "Absent": np.eye(12, dtype=np.float32)[9]},
        enrollment_threshold=0.50,
    )
    self.assertEqual(lbl_e.shape, (60,))
    self.assertIn("Alice", names.values())
    self.assertNotIn("Absent", names.values())

  def test_whisper_scd_and_turn_to_diarize_end_to_end(self) -> None:
    wav = _make_two_speaker_wave(sr=16000, seg_sec=3.0, n_turns=4)  # 12s
    raw_scd = (
        "<|0.00|> Hello Laura, how are you? <|3.00|>"
        "<|3.00|> <st> Hi Tom, doing great! <|6.00|>"
        "<|6.00|> <st> Ready for the meeting? <|9.00|>"
        "<|9.00|> <st> Yes, let us start. <|12.00|>"
    )
    asr_scd = turn_to_diarize.WhisperSCDASR(precomputed_transcript=raw_scd)
    words, events = asr_scd.transcribe_with_scd(wav)
    self.assertGreaterEqual(len(words), 10)
    # <st> must never leak into lexical word list
    self.assertTrue(all("<st>" not in w.word for w in words))
    self.assertEqual(len(events), 3)
    self.assertAlmostEqual(events[0].time_sec, 3.0, delta=0.2)
    self.assertAlmostEqual(events[1].time_sec, 6.0, delta=0.2)
    self.assertAlmostEqual(events[2].time_sec, 9.0, delta=0.2)

    t2d = turn_to_diarize.TurnToDiarizeDiarizer(
        encoder=_PitchMockEncoder(),
        asr_scd=asr_scd,
        max_turn_sec=5.0,
    )
    turns = t2d(wav, num_speakers=2, scd_events=events)
    self.assertEqual(len(turns), 4)
    self.assertEqual(len(t2d.last_cannot_link_pairs), 3)
    # Alternating speakers across all 4 turns
    spks = [t.speaker for t in turns]
    self.assertEqual(spks, ["1", "2", "1", "2"])

    # Full Turn-to-Diarize + optional DiarizationLM refinement
    mock_refiner = llm.DiarizationLMRefiner(
        completion_fn=lambda p: p.split(" --> ")[0] + " [eod]"
    )
    transcript = t2d.diarize_transcript(
        wav,
        utterance_id="meeting_t2d",
        num_speakers=2,
        llm_refiner=mock_refiner,
    )
    self.assertEqual(len(transcript.scd_events), 3)
    self.assertIn("<speaker:1>", transcript.to_text())
    self.assertIn("<speaker:2>", transcript.to_text())
    self.assertIn("scd_events", transcript.to_dict())

    # Long-turn internal split must NOT add cannot-link inside the same turn
    spans, cl_pairs = t2d._build_turns_and_constraints(
        duration_sec=20.0, scd_events=[12.0]
    )
    # [0, 12] splits into 3 sub-spans (max_turn_sec=5), [12, 20] into 2
    self.assertEqual(len(spans), 5)
    # Only ONE cannot-link across the actual <st> boundary (idx 2 -> 3)
    self.assertEqual(cl_pairs, [(2, 3)])

  def test_whisper_scd_hf_export_compat_and_boundary_parsing(self) -> None:
    import os
    import types as py_types

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = {
          "model_type": "whisper",
          "speaker_turn_token": "<st>",
          "speaker_turn_token_id": 50360,
          "speaker_turn_token_mode": "repurpose_startoflm",
      }
      with open(os.path.join(tmpdir, "config.json"), "w") as fh:
        json.dump(cfg, fh)

      asr = turn_to_diarize.WhisperSCDASR(tmpdir)
      self.assertEqual(asr.scd_token, "<st>")
      self.assertEqual(asr.scd_token_id, 50360)
      self.assertEqual(asr.scd_token_mode, "repurpose_startoflm")
      self.assertIn("<|startoflm|>", asr._scd_aliases())

      # Ensure unsuppression removes scd_token_id from generation_config
      fake_gen = py_types.SimpleNamespace(
          suppress_tokens=[1, 2, 50360, 50361],
          begin_suppress_tokens=[220, 50360],
      )
      asr.model = py_types.SimpleNamespace(
          config=py_types.SimpleNamespace(
              speaker_turn_token="<st>",
              speaker_turn_token_id=50360,
              speaker_turn_token_mode="repurpose_startoflm",
          ),
          generation_config=fake_gen,
      )
      asr._ensure_unsuppressed_scd_token()
      self.assertNotIn(50360, fake_gen.suppress_tokens)
      self.assertNotIn(50360, fake_gen.begin_suppress_tokens)

      # Isolated <st> between timestamps + trailing <st> stripped cleanly
      raw_edge = (
          "<|0.00|> First speaker talks <|2.00|>"
          "<|2.00|> <st> <|2.20|>"
          "<|2.20|> Second speaker replies <st> <|4.00|>"
      )
      words, events = turn_to_diarize.parse_scd_transcript(
          raw_edge,
          chunk_dur_sec=4.0,
          scd_aliases=asr._scd_aliases(),
      )
      self.assertEqual(
          [w.word for w in words],
          ["first", "speaker", "talks", "second", "speaker", "replies"],
      )
      self.assertEqual(len(events), 1)
      self.assertEqual(events[0].word_index, 3)
      self.assertAlmostEqual(events[0].time_sec, 2.1, delta=0.15)

      # Zero-gap isolated <st> between equal timestamps must NOT shift by +0.5s
      raw_zero = (
          "<|0.00|> First speaker <|2.00|><st><|2.00|> Second speaker <|4.00|>"
      )
      wz, ez = turn_to_diarize.parse_scd_transcript(
          raw_zero, chunk_dur_sec=4.0, scd_aliases=asr._scd_aliases()
      )
      self.assertEqual(
          [w.word for w in wz], ["first", "speaker", "second", "speaker"]
      )
      self.assertEqual(len(ez), 1)
      self.assertEqual(ez[0].word_index, 2)
      self.assertAlmostEqual(ez[0].time_sec, 2.0, delta=1e-4)

      # Repurposed <|startoflm|> fallback parses identically
      raw_legacy = "<|0.00|> Hello <|1.50|> <|startoflm|> world <|3.00|>"
      w2, e2 = turn_to_diarize.parse_scd_transcript(
          raw_legacy, chunk_dur_sec=3.0, scd_aliases=asr._scd_aliases()
      )
      self.assertEqual([w.word for w in w2], ["hello", "world"])
      self.assertEqual(len(e2), 1)
      self.assertEqual(e2[0].word_index, 1)

  def test_hybrid_powerset_scd_fusion_and_pipeline_integration(self) -> None:
    # Case 1: Acoustically similar voices collapsed to speaker 0 across t=5.0s,
    # with speaker 1 having runner-up posterior mass on the right side.
    n_f = 250  # 10s @ 0.04s/frame
    probs = np.zeros((n_f, 2), dtype=np.float32)
    probs[:125, 0] = 0.90
    probs[:125, 1] = 0.10
    probs[125:, 0] = 0.55
    probs[125:, 1] = 0.45
    fused = turn_to_diarize.fuse_powerset_with_scd(
        probs,
        frame_dt=0.04,
        scd_events=[types.SpeakerChangeEvent(time_sec=5.0, word_index=5)],
        scd_boost=0.35,
    )
    # Left stays speaker 0, right flips cleanly to speaker 1!
    self.assertEqual(int(np.argmax(np.mean(fused[:120], axis=0))), 0)
    self.assertEqual(int(np.argmax(np.mean(fused[130:], axis=0))), 1)

    # Case 2: Sluggish boundary transition snapped cleanly onto t=5.0s
    probs2 = np.zeros((n_f, 2), dtype=np.float32)
    probs2[:115, 0] = 0.95
    probs2[:115, 1] = 0.05
    probs2[115:135, 0] = 0.48
    probs2[115:135, 1] = 0.52  # Smear starts too early at 4.6s
    probs2[135:, 0] = 0.05
    probs2[135:, 1] = 0.95
    fused2 = turn_to_diarize.fuse_powerset_with_scd(
        probs2, frame_dt=0.04, scd_events=[5.0]
    )
    # Frames just before t=5.0s (idx 120..124) should snap back to speaker 0
    self.assertEqual(int(np.argmax(np.mean(fused2[120:125], axis=0))), 0)
    self.assertEqual(int(np.argmax(np.mean(fused2[125:130], axis=0))), 1)

    # Verify DiarizersPipeline wires WhisperSCDASR + TurnToDiarizeDiarizer
    pipe_t2d = pipeline.DiarizersPipeline.from_profile("turn-to-diarize")
    self.assertIsInstance(pipe_t2d.asr_backend, turn_to_diarize.WhisperSCDASR)
    self.assertIsInstance(
        pipe_t2d.diarizer_backend, turn_to_diarize.TurnToDiarizeDiarizer
    )

    # Verify DiarizersPipeline wires hybrid-scd profile (FlaxSegment +
    # WhisperSCDASR + powerset_ward + use_scd_fusion + DiarizationLM-E4B-v2)
    pipe_hyb = pipeline.DiarizersPipeline.from_profile("hybrid-scd")
    self.assertIsInstance(pipe_hyb.asr_backend, turn_to_diarize.WhisperSCDASR)
    self.assertIsInstance(
        pipe_hyb.diarizer_backend, diarization.ECAPASpectralDiarizer
    )
    self.assertTrue(pipe_hyb.use_scd_fusion)
    self.assertIsNotNone(pipe_hyb.llm_refiner)


class TestStreamingDiarizer(unittest.TestCase):
  """Tests causal online StreamingDiarizer chunking, centroids, & recluster."""

  def test_online_streaming_chunks_reclustering_and_profile(self) -> None:
    wav = _make_two_speaker_wave(sr=16000, seg_sec=3.0, n_turns=4)  # 12s

    class _OnlineSegMock:
      is_onnx_runner = True  # Works with numpy arrays directly

      def __call__(self, arr: np.ndarray) -> np.ndarray:
        bsz = arr.shape[0]
        n_f = max(1, int(round(arr.shape[1] / 320.0)))
        lp = np.full((bsz, n_f, 7), -10.0, dtype=np.float32)
        lp[:, :, 1] = 0.0  # Single active local speaker per causal window
        return lp

    cfg = streaming.StreamingConfig(
        chunk_duration_sec=1.0,
        context_duration_sec=4.0,
        cosine_threshold=0.55,
        recluster_interval_chunks=4,
        max_history_embeddings=50,
    )
    sd = streaming.StreamingDiarizer(
        segmentation_model=_OnlineSegMock(),
        encoder=_PitchMockEncoder(),
        config=cfg,
    )

    # Feed audio in 250ms microphone packets via stream()
    pkt_samp = 4000
    packets = [wav[i:i + pkt_samp] for i in range(0, len(wav), pkt_samp)]
    results = list(sd.stream(packets))
    self.assertEqual(len(results), 12)
    self.assertEqual(sd.num_speakers, 2)
    self.assertLessEqual(len(sd._centroids), cfg.max_speakers)
    self.assertTrue(any(r.reclustered for r in results))

    all_turns = sd.get_all_turns()
    self.assertGreaterEqual(len(all_turns), 4)
    # First turn (~0-3s) and second turn (~3-6s) must have different speakers
    self.assertNotEqual(all_turns[0].speaker, all_turns[1].speaker)
    # Speaker 1 returns on turn 3 (~6-9s)
    self.assertEqual(all_turns[0].speaker, all_turns[2].speaker)

    # Full-file callable mode matches pipeline contract
    batch_turns = sd(wav)
    self.assertGreaterEqual(len(batch_turns), 4)
    self.assertIsNotNone(sd.last_frame_probs)

    # Profile wiring
    pipe_st = pipeline.DiarizersPipeline.from_profile("streaming")
    self.assertIsInstance(
        pipe_st.diarizer_backend, streaming.StreamingDiarizer
    )


class TestV2ProfilesAndDoctorCLI(unittest.TestCase):
  """Tests v2.0.0 version, Apache-2.0 defaults, new profiles, and doctor CLI."""

  def test_profiles_aliases_and_doctor_cli(self) -> None:
    self.assertEqual(diarizers.__version__, "2.0.0")
    self.assertTrue(
        flaxsegment_backend.is_flaxsegment_model_id(
            configs.DEFAULT_SEGMENTATION_MODEL
        )
    )

    # New v2 profiles & aliases
    p_hyb = configs.resolve_pipeline_profile("hybrid-scd")
    self.assertEqual(configs.resolve_pipeline_profile("hybrid"), p_hyb)
    self.assertEqual(configs.resolve_pipeline_profile("powerset-scd"), p_hyb)
    self.assertEqual(configs.resolve_pipeline_profile("scd-fusion"), p_hyb)
    self.assertEqual(p_hyb.diarization.diarization_mode, "powerset_ward")
    self.assertEqual(p_hyb.asr_backend, "whisper-scd")
    self.assertEqual(p_hyb.asr_model, configs.DEFAULT_WHISPER_SCD_MODEL)

    p_t2d = configs.resolve_pipeline_profile("turn-to-diarize")
    self.assertEqual(configs.resolve_pipeline_profile("t2d"), p_t2d)
    self.assertEqual(configs.resolve_pipeline_profile("whisper-scd"), p_t2d)
    self.assertEqual(p_t2d.diarization.diarization_mode, "turn_to_diarize")

    p_st = configs.resolve_pipeline_profile("streaming")
    self.assertEqual(configs.resolve_pipeline_profile("online"), p_st)
    self.assertEqual(configs.resolve_pipeline_profile("live"), p_st)
    self.assertEqual(configs.resolve_pipeline_profile("causal"), p_st)
    self.assertEqual(p_st.diarization.diarization_mode, "streaming")
    self.assertEqual(
        p_st.diarization.segmentation_model,
        configs.DEFAULT_FLAXSEGMENT_CAUSAL_MODEL,
    )

    # All standard profiles now default to Apache-2.0 FlaxSegment
    for pname in ("best-quality", "max", "balanced", "fast", "acoustic-only"):
      prof = configs.resolve_pipeline_profile(pname)
      self.assertTrue(
          flaxsegment_backend.is_flaxsegment_model_id(
              prof.diarization.segmentation_model
          ),
          msg=f"profile={pname}",
      )

    # `diarizers doctor` human-readable & JSON output
    buf_txt = io.StringIO()
    with contextlib.redirect_stdout(buf_txt):
      cli.main(["doctor"])
    txt_out = buf_txt.getvalue()
    self.assertIn("Diarizers v2.0.0 Doctor", txt_out)
    self.assertIn("Apache-2.0", txt_out)

    buf_json = io.StringIO()
    with contextlib.redirect_stdout(buf_json):
      cli.main(["doctor", "--json"])
    rep = json.loads(buf_json.getvalue())
    self.assertEqual(rep["diarizers_version"], "2.0.0")
    self.assertTrue(rep["zero_token_default_segmentation"])
    self.assertTrue(rep["apache2_zero_token_ready"])
    self.assertIn("acceleration", rep)
    self.assertIn("core_packages", rep)


if __name__ == "__main__":
  unittest.main()
