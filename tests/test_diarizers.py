"""Comprehensive unit tests for the unified Diarizers v1.0.1 package."""

import json
import os
import tempfile
import unittest
import warnings

import numpy as np

from diarizers import alignment
from diarizers import asr
from diarizers import cli
from diarizers import configs
from diarizers import dataprep
from diarizers import diarization
from diarizers import evaluation
from diarizers import llm
from diarizers import pipeline
from diarizers import spectral
from diarizers import types

if diarization.torch is not None:
  diarization.torch.set_num_threads(4)


class TestTypesAndConfigs(unittest.TestCase):
  """Tests data structures and export formats in types.py and configs.py."""

  def test_presets_and_prompt_config(self) -> None:
    self.assertEqual(configs.FISHER_TELEPHONY_PRESET.min_clusters, 2)
    self.assertEqual(configs.FISHER_TELEPHONY_PRESET.max_clusters, 2)
    self.assertEqual(configs.CALLHOME_TELEPHONY_PRESET.max_clusters, 6)
    self.assertEqual(configs.MEETING_MULTISPK_PRESET.max_clusters, 10)
    self.assertTrue(configs.DEFAULT_PROMPT_CONFIG.use_gemma_turn_template)
    self.assertTrue(configs.DEFAULT_PROMPT_CONFIG.use_locality_gate)
    ws = types.WordSegment(word="hi", start=0.1, end=0.5, speaker="1")
    self.assertEqual(ws.to_dict()["speaker"], "1")

  def test_diarized_transcript_exports(self) -> None:
    words = [
        types.DiarizedWord(
            word="hello", start=0.0, end=0.5, acoustic_speaker="1", speaker="1"
        ),
        types.DiarizedWord(
            word="world", start=0.5, end=1.0, acoustic_speaker="1", speaker="1"
        ),
        types.DiarizedWord(
            word="hi", start=1.2, end=1.6, acoustic_speaker="2", speaker="2"
        ),
    ]
    dt = types.DiarizedTranscript(
        utterance_id="utt_01",
        words=words,
        hyp_text="hello world hi",
        hyp_spk="1 1 2",
        hyp_spk_llm_raw="1 1 2",
        hyp_spk_llm="1 1 2",
        diarized_before_llm="<speaker:1> hello world <speaker:2> hi",
        diarized_after_llm="<speaker:1> hello world <speaker:2> hi",
    )
    self.assertEqual(dt.word_list(), ["hello", "world", "hi"])
    self.assertEqual(dt.speaker_list(), ["1", "1", "2"])
    self.assertIn("<speaker:1> hello world <speaker:2> hi", dt.to_text())
    self.assertIn(
        "<speaker:1> hello world \n <speaker:2> hi",
        dt.to_text(use_new_line=True),
    )
    rttm = dt.to_rttm()
    self.assertIn("SPEAKER utt_01 1 0.000 1.000", rttm)
    self.assertIn("SPEAKER utt_01 1 1.200 0.400", rttm)
    srt = dt.to_srt()
    self.assertIn("00:00:00,000 --> 00:00:01,000", srt)
    self.assertIn("[Speaker 1] hello world", srt)
    vtt = dt.to_vtt()
    self.assertTrue(vtt.startswith("WEBVTT"))
    self.assertIn("<v Speaker 2>hi", vtt)
    parsed = json.loads(dt.to_json())
    self.assertEqual(parsed["utterance_id"], "utt_01")
    self.assertEqual(parsed["hyp_text"], "hello world hi")
    self.assertEqual(parsed["hyp_spk_llm"], "1 1 2")

  def test_empty_transcript(self) -> None:
    dt = types.DiarizedTranscript(utterance_id="empty")
    self.assertEqual(dt.to_text(), "")
    self.assertEqual(dt.to_rttm(), "")
    self.assertEqual(dt.to_srt(), "")
    self.assertEqual(dt.to_vtt(), "WEBVTT")


class TestAlignmentAndLGTPST(unittest.TestCase):
  """Tests word-speaker alignment, TPST, LG-TPST, and chunk reconciliation."""

  def test_normalize_text_and_speakers_transform(self) -> None:
    self.assertEqual(
        alignment.normalize_text("Hello, World! Don't stop..."),
        "hello world dont stop",
    )
    self.assertEqual(alignment.normalize_text(""), "")
    self.assertEqual(
        alignment.speakers_transform(["spk_B", "spk_B", "spk_A", "spk_C"]),
        ["1", "1", "2", "3"],
    )

  def test_assign_speakers_fixes_all_2024_bugs(self) -> None:
    asr_words = [
        {"word": "hello", "timestamp": (0.1, 0.4)},
        {"word": "gapword", "timestamp": (1.05, 1.10)},
        {"word": "inverted", "timestamp": (2.5, 2.2)},
        {"word": "none_end", "timestamp": (2.6, None)},
    ]
    diar_turns = [
        {"segment": {"start": 0.0, "end": 1.0}, "speaker": "SPEAKER_09"},
        {"segment": {"start": 2.0, "end": 3.0}, "speaker": "SPEAKER_02"},
    ]
    spks = alignment.assign_speakers(asr_words, diar_turns)
    self.assertEqual(spks, ["1", "1", "2", "2"])
    self.assertEqual(alignment.assign_speakers([], diar_turns), [])
    self.assertEqual(alignment.assign_speakers(asr_words, []), ["1"] * 4)

  def test_diarized_text_roundtrip_and_malformed_tags(self) -> None:
    words = ["hello", "there", "general", "kenobi"]
    spks = ["1", "1", "2", "2"]
    diar_str = alignment.create_diarized_text(words, spks)
    self.assertEqual(
        diar_str, "<speaker:1> hello there <speaker:2> general kenobi"
    )
    ext_w, ext_s = alignment.extract_text_and_spk(diar_str)
    self.assertEqual(ext_w, "hello there general kenobi")
    self.assertEqual(ext_s, "1 1 2 2")

    malformed = "<speaker:1> hello <speaker:abc> world <speaker:99> friend"
    mw, ms = alignment.extract_text_and_spk(malformed)
    self.assertEqual(mw, "hello world friend")
    self.assertEqual(ms, "1 1 1")

  def test_tpst_preserves_word_count_under_hallucinations(self) -> None:
    tgt_text = "one two three four five six"
    tgt_spk = "1 1 1 2 2 2"
    src_text = "one two three extra four five"
    src_spk = "1 1 2 2 2 2"
    transferred = alignment.transcript_preserving_speaker_transfer(
        src_text=src_text,
        src_spk=src_spk,
        tgt_text=tgt_text,
        tgt_spk=tgt_spk,
    )
    self.assertEqual(len(transferred.split()), 6)
    self.assertEqual(transferred, "1 1 2 2 2 2")

  def test_lg_tpst_absorbs_ghost_and_gates_long_monologue_flips(self) -> None:
    hyp_spks = ["1"] * 20 + ["2"] * 20 + ["3"] * 20 + ["4", "4"]
    llm_spks = (
        ["1"] * 18 + ["2"] * 2 + ["2"] * 5 + ["1"] * 15 + ["3"] * 22
    )
    gated = alignment.apply_locality_gated_speaker_transfer(
        hyp_spks,
        llm_spks,
        max_local_span_words=5,
        max_ghost_cluster_words=12,
    )
    self.assertEqual(len(gated), len(hyp_spks))
    self.assertEqual(gated[18:20], ["2", "2"])
    self.assertEqual(gated[25:40], ["2"] * 15)
    self.assertEqual(gated[60:62], ["3", "3"])

  def test_chunker_and_hungarian_reconciliation(self) -> None:
    words = [f"w{i}" for i in range(30)]
    spks = ["1"] * 15 + ["2"] * 15
    chunker = alignment.UtteranceChunker(
        max_input_length=60, max_target_length=60
    )
    chunks = list(chunker.chunk_utterance_fields(words, spks, spks, "u1"))
    self.assertGreater(len(chunks), 1)
    completions = [c["target"] for c in chunks]
    raw_s, gated_s = alignment.reconcile_chunk_speakers_hungarian(
        words, spks, completions, chunker=chunker
    )
    self.assertEqual(len(raw_s.split()), 30)
    self.assertEqual(gated_s.split(), spks)


class TestSpectralAndDiarization(unittest.TestCase):
  """Tests clean-room SpectralClusterer and ECAPASpectralDiarizer."""

  def test_spectral_clusterer_separates_orthogonal_clusters(self) -> None:
    rng = np.random.default_rng(42)
    c1 = np.tile([1.0, 0.0, 0.0, 0.0], (25, 1)) + 0.03 * rng.normal(
        size=(25, 4)
    )
    c2 = np.tile([0.0, 1.0, 0.0, 0.0], (25, 1)) + 0.03 * rng.normal(
        size=(25, 4)
    )
    embs = np.vstack([c1, c2])
    clusterer = spectral.SpectralClusterer(min_clusters=2, max_clusters=4)
    labels = clusterer.predict(embs, num_clusters=2)
    self.assertEqual(len(labels), 50)
    self.assertEqual(len(set(labels[:25])), 1)
    self.assertEqual(len(set(labels[25:])), 1)
    self.assertNotEqual(labels[0], labels[25])

    auto_labels = clusterer.predict(embs)
    self.assertEqual(len(auto_labels), 50)

    self.assertEqual(len(clusterer.predict(np.zeros((0, 4)))), 0)
    self.assertEqual(list(clusterer.predict(np.ones((1, 4)))), [0])

  def test_ecapa_diarizer_with_mock_encoder_and_audio_io(self) -> None:
    def mock_encoder(batch: np.ndarray) -> np.ndarray:
      b = batch.shape[0]
      out = np.zeros((b, 16), dtype=np.float32)
      half = max(1, b // 2)
      out[:half, 0] = 1.0
      out[half:, 1] = 1.0
      return out

    preset = configs.DiarizationPreset(
        window_frames=20, step_frames=10, min_clusters=2, max_clusters=2
    )
    diar = diarization.ECAPASpectralDiarizer(
        preset=preset, encoder=mock_encoder
    )
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    turns = diar(wav, num_speakers=2)
    self.assertGreaterEqual(len(turns), 1)
    turns_auto = diar(wav, min_speakers=2, max_speakers=3)
    self.assertGreaterEqual(len(turns_auto), 1)
    self.assertEqual(diar(np.array([], dtype=np.float32)), [])

    # Test load_audio_16k resampling from 8000 Hz tuple and WAV file
    wav_8k = wav[::2]
    resampled = diarization.load_audio_16k((wav_8k, 8000), target_sr=16000)
    self.assertEqual(len(resampled), len(wav))

    if diarization.torch is not None:
      model = diarization.SpeechBrainECAPATDNN(in_mels=80, emb_dim=192)
      model.eval()
      dummy_feats = diarization.torch.zeros((2, 30, 80))
      with diarization.torch.no_grad():
        emb_out = model(dummy_feats)
      self.assertEqual(tuple(emb_out.shape), (2, 192))

      # Test standalone PyanNetSegmentation (pyannote/segmentation-3.0)
      seg_net = diarization.PyanNetSegmentation()
      seg_net.eval()
      dummy_wav = diarization.torch.zeros((2, 1, 16000))
      with diarization.torch.no_grad():
        log_probs = seg_net(dummy_wav)
      self.assertEqual(log_probs.shape[0], 2)
      self.assertEqual(log_probs.shape[2], 7)
      probs = np.exp(log_probs.numpy())
      ml_probs = diarization.powerset_probs_to_multilabel(probs[0])
      self.assertEqual(ml_probs.shape[1], 3)

  def test_pyannote_segmentation_vs_sliding_window_diarizer(self) -> None:
    def mock_encoder(batch: np.ndarray) -> np.ndarray:
      b = batch.shape[0]
      out = np.zeros((b, 16), dtype=np.float32)
      for i in range(b):
        # Switch speaker between windows 0..1 and 2..5
        spk = 0 if i < 2 else 1
        out[i, spk] = 1.0
      return out

    def mock_seg_fn(waveform: np.ndarray):
      del waveform
      return [
          (0.0, 1.45, np.ones(50, dtype=np.float32)),
          (1.45, 3.2, np.ones(50, dtype=np.float32)),
      ]

    sr = 16000
    t = np.linspace(0, 3.2, int(3.2 * sr), endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 440.0 * t)

    # 1. Default mode with pyannote/segmentation-3.0 + curve snapping
    diar_pyannote = diarization.ECAPASpectralDiarizer(
        encoder=mock_encoder,
        segmentation_fn=mock_seg_fn,
        segmentation_model="pyannote/segmentation-3.0",
    )
    self.assertEqual(
        diar_pyannote.segmentation_model, "pyannote/segmentation-3.0"
    )
    ml_curves = diar_pyannote.extract_segmentation_curves(wav, sample_rate=sr)
    self.assertIsNotNone(ml_curves)
    assert ml_curves is not None
    self.assertEqual(ml_curves.shape[1], 3)
    turns_pyannote = diar_pyannote(wav, num_speakers=2)
    self.assertEqual(len(turns_pyannote), 2)
    for turn in turns_pyannote:
      self.assertLessEqual(turn.start, turn.end)

    # 2. Pure sliding-window mode ("none", None, "energy_vad")
    for seg_flag in ("none", None, "energy_vad"):
      diar_sliding = diarization.ECAPASpectralDiarizer(
          encoder=mock_encoder,
          segmentation_model=seg_flag,
      )
      self.assertIsNone(diar_sliding.segmentation_model)
      self.assertIsNone(
          diar_sliding.extract_segmentation_curves(wav, sample_rate=sr)
      )
      turns_sliding = diar_sliding(wav, num_speakers=2)
      self.assertEqual(len(turns_sliding), 2)

    # Verify that segmentation_fn snapped the turn boundary near 1.45s
    # whereas pure sliding window used the unsnapped midpoint (1.20s)
    self.assertAlmostEqual(turns_pyannote[0].end, 1.45, delta=0.04)
    self.assertAlmostEqual(turns_sliding[0].end, 1.20, delta=0.01)

    # 3. Monotonicity check under rapid alternating speaker transitions
    times_rapid = [
        (0.0, 1.2),
        (0.4, 1.6),
        (0.8, 2.0),
        (1.2, 2.4),
    ]
    labels_rapid = np.array([0, 1, 0, 1], dtype=np.int32)
    frame_dt = 10.0 / 589.0
    ml_adversarial = np.zeros((200, 3), dtype=np.float32)
    # Place high-flux transition late for idx=1 and early for idx=2
    f_late = int(round(1.12 / frame_dt))
    f_early = int(round(0.88 / frame_dt))
    ml_adversarial[:f_early, 0] = 1.0
    ml_adversarial[f_early:f_late, 1] = 1.0
    ml_adversarial[f_late:, 2] = 1.0
    snapped_bounds = diar_pyannote.snap_turn_boundaries(
        times_rapid, labels_rapid, ml_adversarial
    )
    for b_prev, b_next in zip(snapped_bounds, snapped_bounds[1:]):
      self.assertLessEqual(b_prev, b_next)

    # 4. Direct PyanNetSegmentation module execution when torch is available
    if diarization.torch is not None:
      seg_net = diarization.PyanNetSegmentation()
      seg_net.eval()
      diar_direct = diarization.ECAPASpectralDiarizer(
          encoder=mock_encoder,
          segmentation_model=seg_net,
      )
      ml_direct = diar_direct.extract_segmentation_curves(wav, sample_rate=sr)
      self.assertIsNotNone(ml_direct)
      turns_direct = diar_direct(wav, num_speakers=2)
      self.assertGreaterEqual(len(turns_direct), 1)
      for turn in turns_direct:
        self.assertLessEqual(turn.start, turn.end)

    # 5. Verify ASRConfig & DiarizersConfig defaults
    self.assertEqual(
        configs.DEFAULT_ASR_MODEL, "openai/whisper-large-v3-turbo"
    )
    self.assertEqual(
        configs.DEFAULT_SEGMENTATION_MODEL, configs.DEFAULT_FLAXSEGMENT_MODEL
    )
    self.assertEqual(
        configs.LEGACY_PYANNOTE_SEGMENTATION_MODEL, "pyannote/segmentation-3.0"
    )
    self.assertEqual(
        configs.DEFAULT_ECAPA_MODEL, "speechbrain/spkrec-ecapa-voxceleb"
    )
    self.assertEqual(
        configs.DEFAULT_DIARIZERS_CONFIG.asr.model_name,
        "openai/whisper-large-v3-turbo",
    )
    self.assertEqual(
        configs.DEFAULT_DIARIZERS_CONFIG.diarization.segmentation_model,
        configs.DEFAULT_FLAXSEGMENT_MODEL,
    )
    self.assertEqual(
        configs.DEFAULT_DIARIZERS_CONFIG.diarization,
        configs.FLAXSPEAKER_XL_DIAR_PRESET,
    )
    self.assertEqual(
        configs.DEFAULT_DIARIZERS_CONFIG.llm_model_or_path,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    )


class TestASRrefinerPipelineAndEval(unittest.TestCase):
  """Tests ASR adapters, DiarizationLMRefiner, DiarizersPipeline, and Eval."""

  def test_turns_to_words_and_precomputed_asr(self) -> None:
    turns = [
        {
            "start": 0.0,
            "end": 1.0,
            "speaker": "1",
            "transcript": "Hello world!",
        },
        {
            "start": 1.2,
            "end": 2.0,
            "speaker": "2",
            "transcript": "Good morning",
        },
    ]
    w_segs = asr.turns_to_word_segments(turns)
    self.assertEqual(
        [w.word for w in w_segs], ["hello", "world", "good", "morning"]
    )
    pre_asr = asr.PrecomputedASR(turns)
    self.assertEqual(len(pre_asr()), 4)
    dict_asr = asr.PrecomputedASR(
        [{"word": "Test!", "start": 0.0, "end": 0.5, "speaker": "1"}]
    )
    self.assertEqual(dict_asr()[0].word, "test")

  def test_whisper_asr_with_mock_processor_and_model(self) -> None:
    class _MockInputs:

      def __init__(self) -> None:
        self.input_features = np.zeros((1, 80, 3000), dtype=np.float32)
        self.attention_mask = np.ones((1, 3000), dtype=np.int32)

    class _MockProc:

      def __call__(self, *args, **kwargs) -> _MockInputs:
        del args, kwargs
        return _MockInputs()

      def batch_decode(self, *args, **kwargs):
        del args, kwargs
        return [
            "<|startoftranscript|><|0.00|> Hello world!<|1.20|>"
            "<|1.20|> How are you?<|2.50|><|endoftext|>"
        ]

    class _MockModel:

      def generate(self, *args, **kwargs):
        del args, kwargs
        return [[1, 2, 3]]

    w_asr = asr.WhisperWordASR()
    w_asr.processor = _MockProc()
    w_asr.model = _MockModel()
    words = w_asr(np.zeros(16000 * 2, dtype=np.float32))
    self.assertEqual(
        [w.word for w in words], ["hello", "world", "how", "are", "you"]
    )

  def test_llm_refiner_and_pipeline(self) -> None:
    refiner = llm.DiarizationLMRefiner()
    formatted = refiner.format_model_input("hello --> ")
    self.assertIn("<|turn>user\n", formatted)
    # Identity pass-through when no model is loaded
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)
      self.assertEqual(
          refiner.generate_chunk_completion("<speaker:1> hi --> "),
          "<speaker:1> hi [eod]",
      )

    def mock_completion(prompt: str) -> str:
      self.assertIn("<speaker:1>", prompt)
      return "<speaker:1> hello world <speaker:2> good morning [eod]"

    refiner_mock = llm.DiarizationLMRefiner(completion_fn=mock_completion)
    pre_asr = asr.PrecomputedASR([
        types.WordSegment("hello", 0.0, 0.4),
        types.WordSegment("world", 0.4, 0.8),
        types.WordSegment("good", 1.1, 1.5),
        types.WordSegment("morning", 1.5, 1.9),
    ])

    def mock_diarizer(
        audio_in,
        num_speakers=None,
        min_speakers=None,
        max_speakers=None,
    ):
      del audio_in, num_speakers, min_speakers, max_speakers
      return [
          types.SpeakerTurn(0.0, 1.0, "1"),
          types.SpeakerTurn(1.0, 2.0, "2"),
      ]

    pipe = pipeline.DiarizersPipeline(
        asr_backend=pre_asr,
        diarizer_backend=mock_diarizer,
        llm_refiner=refiner_mock,
    )
    res = pipe(np.zeros(1600, dtype=np.float32), utterance_id="demo_01")
    self.assertEqual(res.utterance_id, "demo_01")
    self.assertEqual(res.word_list(), ["hello", "world", "good", "morning"])
    self.assertEqual(res.speaker_list(), ["1", "1", "2", "2"])

    refined_dict = refiner_mock.refine_json_dict({
        "utterances": [{
            "utterance_id": "u1",
            "hyp_text": "hello world good morning",
            "hyp_spk": "1 2 2 2",
        }]
    })
    self.assertEqual(
        refined_dict["utterances"][0]["hyp_spk_llm"], "1 1 2 2"
    )

  def test_evaluation_and_bootstrap_ci(self) -> None:
    synth = dataprep.generate_synthetic_dataset(num_utterances=6, seed=7)
    base_eval = evaluation.evaluate_json_dict(
        synth, hyp_spk_field="hyp_spk"
    )
    ora_eval = evaluation.evaluate_json_dict(
        synth, hyp_spk_field="hyp_spk_oracle"
    )
    self.assertLessEqual(ora_eval["WDER"], base_eval["WDER"])
    ci = evaluation.bootstrap_paired_ci(
        base_eval["utterances"],
        ora_eval["utterances"],
        num_resamples=200,
        seed=7,
    )
    self.assertIn("WDER", ci)
    self.assertIn("cpWER", ci)

  def test_cli_prepare_evaluate_and_infer(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      synth_path = os.path.join(tmpdir, "synth.json")
      sft_path = os.path.join(tmpdir, "sft.json")
      eval_path = os.path.join(tmpdir, "eval.json")
      infer_path = os.path.join(tmpdir, "infer.json")
      cli.main([
          "prepare-data",
          "--generate_synthetic",
          "--num_synthetic",
          "4",
          "--output_json",
          synth_path,
      ])
      self.assertTrue(os.path.isfile(synth_path))
      cli.main([
          "prepare-data",
          "--input_json",
          synth_path,
          "--output_json",
          sft_path,
      ])
      with open(sft_path, "r", encoding="utf-8") as f:
        sft_rows = json.load(f)
      self.assertGreater(len(sft_rows), 0)
      cli.main([
          "evaluate",
          "--input_json",
          synth_path,
          "--output_json",
          eval_path,
      ])
      self.assertTrue(os.path.isfile(eval_path))
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cli.main([
            "infer",
            "--input_json",
            synth_path,
            "--output_json",
            infer_path,
        ])
      self.assertTrue(os.path.isfile(infer_path))

  def test_readme_quickstart_and_cli_aliases(self) -> None:
    import diarizers

    # 1. Verify eigen_threshold=0.45 default in presets and SpectralClusterer
    self.assertAlmostEqual(
        configs.FISHER_TELEPHONY_PRESET.eigen_threshold, 0.45
    )
    self.assertAlmostEqual(
        configs.MEETING_MULTISPK_PRESET.eigen_threshold, 0.45
    )
    sc_default = spectral.SpectralClusterer(min_clusters=2, max_clusters=6)
    self.assertAlmostEqual(sc_default.eigen_threshold, 0.45)
    # Eigenvalues [0.001, 0.12, 0.28, 0.39, 0.68, 0.85] -> 4 clusters
    eigs = np.array([0.001, 0.12, 0.28, 0.39, 0.68, 0.85])
    self.assertEqual(sc_default.estimate_num_clusters(eigs), 4)

    # 2. Verify DiarizationPipeline / Pipeline kwargs and DiarizedTranscript
    pre_asr = asr.PrecomputedASR([
        types.WordSegment("hello", 0.0, 0.4),
        types.WordSegment("world", 0.4, 0.8),
        types.WordSegment("good", 1.1, 1.5),
        types.WordSegment("morning", 1.5, 1.9),
    ])

    def mock_diar(
        audio_in,
        num_speakers=None,
        min_speakers=None,
        max_speakers=None,
    ):
      del audio_in, num_speakers, min_speakers, max_speakers
      return [
          types.SpeakerTurn(0.0, 1.0, "1"),
          types.SpeakerTurn(1.0, 2.0, "2"),
      ]

    pipe = diarizers.DiarizationPipeline(
        asr=pre_asr,
        diarizer=mock_diar,
        llm_refiner=None,
        use_locality_gate=True,
    )
    self.assertTrue(pipe.prompt_config.use_locality_gate)
    res = pipe(np.zeros(1600, dtype=np.float32), num_speakers=2)
    self.assertIn(
        "<speaker:1> hello world <speaker:2> good morning",
        res.to_diarized_text(),
    )
    self.assertIn(
        "SPEAKER conversation 1",
        res.to_rttm(recording_id="conversation"),
    )

    # 3. Verify DiarizationLMRefiner(model_path=...), refine_transcript, LG-TPST
    refiner = diarizers.DiarizationLMRefiner(
        model_path="diarizers-community/DiarizationLM-Gemma-4-E4B-v1",
        completion_fn=lambda p: (
            "<speaker:1> hello how are <speaker:2> you i am doing great "
            "thanks [eod]"
        ),
    )
    self.assertEqual(
        refiner.model_path_or_repo,
        "diarizers-community/DiarizationLM-Gemma-4-E4B-v1",
    )
    hyp_diar = (
        "<speaker:1> hello how are you <speaker:2> i am doing great thanks"
    )
    llm_text, llm_spk = refiner.refine_transcript(hyp_diar)
    hyp_text, hyp_spk = diarizers.extract_text_and_spk(hyp_diar)
    transferred = diarizers.locality_gated_speaker_transfer(
        hyp_text=hyp_text,
        hyp_spk=hyp_spk,
        llm_text=llm_text,
        llm_spk=llm_spk,
    )
    self.assertEqual(len(transferred.split()), len(hyp_text.split()))
    self.assertIs(diarizers.ChunkedPromptBuilder, alignment.UtteranceChunker)
    self.assertIs(
        diarizers.tpst_align, alignment.transcript_preserving_speaker_transfer
    )

    # 4. Verify CLI hyphenated flags and subcommand aliases
    with tempfile.TemporaryDirectory() as tmpdir:
      synth_p = os.path.join(tmpdir, "synth.json")
      sft_p = os.path.join(tmpdir, "sft.json")
      run_p = os.path.join(tmpdir, "run.json")
      cli.main([
          "prepare-sft-data",
          "--generate-synthetic",
          "--num-synthetic",
          "4",
          "--output-json",
          synth_p,
      ])
      cli.main([
          "prepare-sft-data",
          "--input-json",
          synth_p,
          "--output-json",
          sft_p,
      ])
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cli.main([
            "run",
            "--input-json",
            synth_p,
            "--output-json",
            run_p,
        ])
      cli.main([
          "evaluate",
          "--input-json",
          run_p,
          "--bootstrap-samples",
          "50",
      ])
      self.assertTrue(os.path.isfile(sft_p))
      self.assertTrue(os.path.isfile(run_p))

  def test_chunker_overlap_words_and_permuted_reconciliation(self) -> None:
    words = [f"word{i}" for i in range(20)]
    spks = ["1"] * 10 + ["2"] * 10
    builder = alignment.ChunkedPromptBuilder(
        max_input_length=70, max_target_length=70, overlap_words=4
    )
    chunks = list(builder.chunk_utterance_fields(words, spks, spks, "u_ov"))
    self.assertGreater(len(chunks), 1)
    # Verify consecutive chunks overlap by up to 4 words
    self.assertLess(chunks[1]["start_idx"], chunks[0]["end_idx"])

    # Simulate speaker permutation in later chunks (1 <-> 2 swapped)
    comps = []
    for idx, ch in enumerate(chunks):
      cw = ch["words"].split()
      cs = ch["input_spk"].split()
      if idx % 2 == 1:
        cs = ["2" if s == "1" else "1" for s in cs]
      comps.append(alignment.create_diarized_text(cw, cs) + " [eod]")

    raw_s, gated_s = alignment.reconcile_chunk_speakers_hungarian(
        words, spks, comps, chunker=builder
    )
    self.assertEqual(len(raw_s.split()), len(words))
    self.assertEqual(gated_s.split(), spks)

  def test_dp_and_myers_levenshtein_parity(self) -> None:
    w1 = ["hello", "world", "how", "are", "you", "doing", "today"]
    w2 = ["hello", "there", "world", "how", "you", "doing", "now"]
    dp_dist, dp_align = alignment._dp_levenshtein(w1, w2)
    myers_dist, myers_align = alignment.levenshtein_with_edits(
        " ".join(w1), " ".join(w2)
    )
    fast_dist = alignment.levenshtein_distance(w1, w2)
    self.assertEqual(dp_dist, myers_dist)
    self.assertEqual(dp_dist, fast_dist)
    self.assertEqual(len(dp_align), len(myers_align))

  def test_audiocpp_asr_with_mock_cli(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      cli_script = os.path.join(tmpdir, "mock_audiocpp.sh")
      with open(cli_script, "w", encoding="utf-8") as f:
        f.write(
            "#!/bin/sh\n"
            "while [ $# -gt 0 ]; do\n"
            '  if [ "$1" = "--text-out" ]; then\n'
            '    echo "Hello from Qwen3 ASR!" > "$2"\n'
            "    shift 2\n"
            "  else\n"
            "    shift\n"
            "  fi\n"
            "done\n"
        )
      os.chmod(cli_script, 0o755)
      acpp = asr.AudioCppASR(
          gguf_model_path="dummy.gguf",
          audiocpp_cli_path=cli_script,
          chunk_seconds=5,
      )
      self.assertEqual(acpp(np.array([], dtype=np.float32)), [])
      segs = acpp(np.zeros(8000, dtype=np.float32))
      self.assertEqual(
          [s.word for s in segs], ["hello", "from", "qwen3", "asr"]
      )

  def test_train_config_and_prepare_sft_records(self) -> None:
    from diarizers import train

    cfg = train.TrainingConfig(lora_rank=128, max_seq_length=2048)
    self.assertEqual(cfg.lora_rank, 128)
    self.assertEqual(cfg.max_seq_length, 2048)
    with tempfile.TemporaryDirectory() as tmpdir:
      synth_p = os.path.join(tmpdir, "synth.json")
      synth = dataprep.generate_synthetic_dataset(num_utterances=2, seed=1)
      with open(synth_p, "w", encoding="utf-8") as f:
        json.dump(synth, f)
      recs = train.prepare_sft_records_from_json(synth_p)
      self.assertGreater(len(recs), 0)
      list_p = os.path.join(tmpdir, "list.json")
      with open(list_p, "w", encoding="utf-8") as f:
        json.dump(recs, f)
      self.assertEqual(
          len(train.prepare_sft_records_from_json(list_p)), len(recs)
      )

  def test_export_gguf_skip_and_mock_quantize(self) -> None:
    from diarizers import export

    with tempfile.TemporaryDirectory() as tmpdir:
      out_gguf = os.path.join(tmpdir, "model.gguf")
      res_skip = export.export_gguf_q4_k_m(
          hf_model_dir=tmpdir,
          output_gguf_path=out_gguf,
          llama_cpp_dir=os.path.join(tmpdir, "nonexistent"),
      )
      self.assertEqual(res_skip["status"], "skipped")

      llama_dir = os.path.join(tmpdir, "llama.cpp")
      bin_dir = os.path.join(llama_dir, "build", "bin")
      os.makedirs(bin_dir, exist_ok=True)
      conv_py = os.path.join(llama_dir, "convert_hf_to_gguf.py")
      with open(conv_py, "w", encoding="utf-8") as f:
        f.write(
            "import sys\n"
            "idx = sys.argv.index('--outfile')\n"
            "open(sys.argv[idx + 1], 'wb').write(b'GGUF_F16')\n"
        )
      quant_sh = os.path.join(bin_dir, "llama-quantize")
      with open(quant_sh, "w", encoding="utf-8") as f:
        f.write("#!/bin/sh\ncp \"$1\" \"$2\"\n")
      os.chmod(quant_sh, 0o755)

      res_ok = export.export_gguf_q4_k_m(
          hf_model_dir=tmpdir,
          output_gguf_path=out_gguf,
          llama_cpp_dir=llama_dir,
      )
      self.assertEqual(res_ok["status"], "completed")
      self.assertTrue(os.path.isfile(out_gguf))

      # Also test path without .gguf suffix to ensure output is not deleted
      out_bin = os.path.join(tmpdir, "model_q4_bin")
      res_bin = export.export_gguf_q4_k_m(
          hf_model_dir=tmpdir,
          output_gguf_path=out_bin,
          llama_cpp_dir=llama_dir,
      )
      self.assertEqual(res_bin["status"], "completed")
      self.assertTrue(os.path.isfile(out_bin))

  def test_review_fixes_regression(self) -> None:
    import diarizers

    # 1. AMI_MEETING_PRESET and PromptConfig defaults
    self.assertEqual(diarizers.AMI_MEETING_PRESET.min_clusters, 3)
    self.assertEqual(diarizers.AMI_MEETING_PRESET.max_clusters, 5)
    self.assertEqual(
        diarizers.DEFAULT_PROMPT_CONFIG.max_two_spk_span_words, 15
    )
    self.assertEqual(
        diarizers.DEFAULT_PROMPT_CONFIG.max_ghost_cluster_words, 15
    )

    # 2. _cosine_kmeans updates centroid when sample 0 is the only member
    pts = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.1, 0.99]], dtype=np.float64
    )
    labels_km = spectral._cosine_kmeans(pts, n_clusters=2, max_iter=10)
    self.assertEqual(len(labels_km), 3)
    self.assertNotEqual(labels_km[0], labels_km[1])
    self.assertEqual(labels_km[1], labels_km[2])

    # 3. extract_text_and_spk preserves attached words (<speaker:2>hello)
    att_w, att_s = diarizers.extract_text_and_spk(
        "<speaker:1> hi <speaker:2>hello world"
    )
    self.assertEqual(att_w, "hi hello world")
    self.assertEqual(att_s, "1 2 2")

    # 4. _deduplicate_repetitions preserves 3-fold repeats and collapses >=5
    self.assertEqual(
        asr._deduplicate_repetitions(["yeah", "yeah", "yeah"]),
        ["yeah", "yeah", "yeah"],
    )
    self.assertEqual(
        len(asr._deduplicate_repetitions(["um"] * 10)),
        4,
    )

    # 5. compute_utterance_metrics and compute_corpus_metrics + validation
    m_utt = diarizers.compute_utterance_metrics(
        ref_text="hello world good morning",
        ref_spk="1 1 2 2",
        hyp_text="hello world good morning",
        hyp_spk="1 1 2 2",
    )
    self.assertAlmostEqual(m_utt["WER"], 0.0)
    self.assertAlmostEqual(m_utt["WDER"], 0.0)
    self.assertAlmostEqual(m_utt["cpWER"], 0.0)

    synth = dataprep.generate_synthetic_dataset(num_utterances=4, seed=9)
    m_corp = diarizers.compute_corpus_metrics(
        synth["utterances"], hyp_spk_field="hyp_spk_oracle"
    )
    self.assertIn("WER", m_corp)
    self.assertIn("WDER", m_corp)
    self.assertIn("cpWER", m_corp)

    with self.assertRaises(ValueError):
      evaluation.evaluate_utterance("a b", "1", "a b", "1 1")
    with self.assertRaises(ValueError):
      evaluation.bootstrap_paired_ci(
          [{"utterance_id": "u1"}],
          [{"utterance_id": "u2"}],
      )

    # 6. flavor filter in build_sft_dataset ("hyp2ora", "deg2ref", "both")
    rows_both = dataprep.build_sft_dataset(synth, flavor="both")
    rows_h2o = dataprep.build_sft_dataset(synth, flavor="hyp2ora")
    rows_d2r = dataprep.build_sft_dataset(synth, flavor="deg2ref")
    self.assertGreater(len(rows_h2o), 0)
    self.assertGreater(len(rows_d2r), 0)
    self.assertEqual(len(rows_both), len(rows_h2o) + len(rows_d2r))
    self.assertTrue(all(r["flavor"] == "hyp2ora" for r in rows_h2o))
    self.assertTrue(all(r["flavor"] == "deg2ref" for r in rows_d2r))

  def test_round1_review_fixes(self) -> None:
    import diarizers
    from diarizers import export
    from unittest import mock

    # 1. [P0-4] truncate_completion_suffix truncates at first occurrence
    raw_comp = (
        "<speaker:1> hello <speaker:2> world [eod] "
        "<speaker:1> hallucinated repeat [eod]<turn|>"
    )
    self.assertEqual(
        diarizers.truncate_completion_suffix(raw_comp),
        "<speaker:1> hello <speaker:2> world",
    )
    self.assertEqual(
        diarizers.truncate_completion_suffix(
            "<speaker:1> hi <turn|> <speaker:2> extra"
        ),
        "<speaker:1> hi",
    )

    # reconcile_chunk_speakers_hungarian ignores post-[eod] hallucinations
    words = ["hello", "world", "good", "morning"]
    spks = ["1", "2", "2", "2"]
    hallucinated_comp = [
        "<speaker:1> hello world <speaker:2> good morning [eod] "
        "<speaker:2> hello world <speaker:1> good morning [eod]<turn|>"
    ]
    raw_s, gated_s = alignment.reconcile_chunk_speakers_hungarian(
        words, spks, hallucinated_comp
    )
    self.assertEqual(raw_s, "1 1 2 2")
    self.assertEqual(gated_s, "1 1 2 2")

    # DiarizationLMRefiner HF backend passes stop_strings and truncates
    class _FakeIds:

      def __init__(self, arr):
        self._arr = arr
        self.shape = arr.shape

      def to(self, device):
        del device
        return self

      def __getitem__(self, item):
        return self._arr[item]

    class _FakeTokOut(dict):

      def __init__(self):
        arr = np.array([[10, 11, 12]], dtype=np.int64)
        super().__init__(input_ids=_FakeIds(arr))
        self.input_ids = self["input_ids"]

      def to(self, device):
        del device
        return self

    class _FakeTokenizer:
      eos_token_id = 2

      def __call__(self, text, return_tensors="pt"):
        del text, return_tensors
        return _FakeTokOut()

      def decode(self, ids, skip_special_tokens=True):
        del ids, skip_special_tokens
        return (
            "<speaker:1> hello <speaker:2> world [eod] "
            "<speaker:2> trailing garbage"
        )

    class _FakeHFModel:
      device = "cpu"

      def generate(self, **kwargs):
        self.last_kwargs = kwargs
        return np.array([[10, 11, 12, 20, 21]], dtype=np.int64)

    ref_hf = llm.DiarizationLMRefiner()
    ref_hf._hf_tokenizer = _FakeTokenizer()
    fake_model = _FakeHFModel()
    ref_hf._hf_model = fake_model
    gen_out = ref_hf.generate_chunk_completion("<speaker:1> hello --> ")
    self.assertEqual(gen_out, "<speaker:1> hello <speaker:2> world")
    self.assertIn("stop_strings", fake_model.last_kwargs)

    # 2. [P0-3] export_merged_safetensors Gemma4ForConditionalGeneration
    class _SavedModel:
      saved_dir = None

      def eval(self):
        return self

      def save_pretrained(self, out_dir, safe_serialization=True):
        del safe_serialization
        _SavedModel.saved_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        with open(
            os.path.join(out_dir, "model.safetensors"), "wb"
        ) as f_out:
          f_out.write(b"SAFETENSORS")

    class _SavedTokenizer:

      def save_pretrained(self, out_dir):
        with open(
            os.path.join(out_dir, "tokenizer_config.json"),
            "w",
            encoding="utf-8",
        ) as f_tok:
          f_tok.write("{}")

    with tempfile.TemporaryDirectory() as tmpdir:
      src_dir = os.path.join(tmpdir, "src_gemma4")
      out_dir = os.path.join(tmpdir, "out_gemma4")
      os.makedirs(src_dir, exist_ok=True)
      with open(
          os.path.join(src_dir, "adapter_config.json"),
          "w",
          encoding="utf-8",
      ) as f_ad:
        json.dump(
            {"base_model_name_or_path": "google/gemma-4-E4B"}, f_ad
        )

      import importlib.machinery
      import sys
      import transformers

      _ = getattr(transformers, "AutoTokenizer", None)
      _ = getattr(transformers, "AutoModelForCausalLM", None)
      _ = getattr(transformers, "Gemma4ForConditionalGeneration", None)
      tf_mod = sys.modules["transformers"]

      fake_peft_mod = mock.MagicMock()
      fake_peft_mod.__spec__ = importlib.machinery.ModuleSpec("peft", None)
      merged_mock = mock.MagicMock()
      merged_mock.merge_and_unload.return_value = _SavedModel()
      fake_peft_mod.PeftModel.from_pretrained.return_value = merged_mock

      with (
          mock.patch.object(
              tf_mod.AutoTokenizer, "from_pretrained"
          ) as m_tok,
          mock.patch.object(
              tf_mod.AutoModelForCausalLM,
              "from_pretrained",
              side_effect=ValueError("Unrecognized Gemma4Config"),
          ),
          mock.patch.object(
              tf_mod,
              "Gemma4ForConditionalGeneration",
              create=True,
          ) as m_g4,
          mock.patch.dict("sys.modules", {"peft": fake_peft_mod}),
      ):
        m_tok.return_value = _SavedTokenizer()
        m_g4.from_pretrained.return_value = _SavedModel()
        res_exp = export.export_merged_safetensors(src_dir, out_dir)
        self.assertTrue(m_g4.from_pretrained.called)
        self.assertTrue(
            os.path.isfile(os.path.join(res_exp, "model.safetensors"))
        )

        # Also test standalone (non-adapter) Gemma-4 export path
        os.remove(os.path.join(src_dir, "adapter_config.json"))
        out_dir_full = os.path.join(tmpdir, "out_gemma4_full")
        m_g4.from_pretrained.reset_mock()
        res_full = export.export_merged_safetensors(src_dir, out_dir_full)
        self.assertTrue(m_g4.from_pretrained.called)
        self.assertTrue(
            os.path.isfile(os.path.join(res_full, "model.safetensors"))
        )

    # 3. [P1-2] Multi-channel stereo audio averaging in load_audio_16k & fbank
    sr = 16000
    n_samples = 1600
    left = np.ones((n_samples, 1), dtype=np.float32) * 0.2
    right = np.ones((n_samples, 1), dtype=np.float32) * 0.6
    stereo = np.hstack([left, right])
    mono = diarization.load_audio_16k((stereo, sr), target_sr=sr)
    self.assertEqual(mono.ndim, 1)
    self.assertTrue(np.allclose(mono, 0.4, atol=1e-5))
    fb_stereo = diarization.compute_log_mel_fbank(stereo, sample_rate=sr)
    fb_mono = diarization.compute_log_mel_fbank(mono, sample_rate=sr)
    self.assertTrue(np.allclose(fb_stereo, fb_mono, atol=1e-5))

    # 4. [P1-3] _ensure_segmentation_model with mock vs nn.Module encoder
    def plain_fn_enc(batch: np.ndarray) -> np.ndarray:
      return np.zeros((batch.shape[0], 16), dtype=np.float32)

    diar_fn = diarization.ECAPASpectralDiarizer(encoder=plain_fn_enc)
    self.assertIsNone(diar_fn._ensure_segmentation_model())

    if diarization.torch is not None:
      from diarizers import flaxsegment_backend

      nn_enc = diarization.SpeechBrainECAPATDNN(in_mels=80, emb_dim=192)
      diar_nn = diarization.ECAPASpectralDiarizer(encoder=nn_enc)
      with mock.patch.object(
          flaxsegment_backend.FlaxSegmentModel,
          "from_pretrained",
          return_value="loaded_flaxseg_net",
      ) as m_fseg:
        loaded = diar_nn._ensure_segmentation_model()
        self.assertEqual(loaded, "loaded_flaxseg_net")
        self.assertTrue(m_fseg.called)

      diar_py = diarization.ECAPASpectralDiarizer(
          encoder=nn_enc, segmentation_model="pyannote/segmentation-3.0"
      )
      with mock.patch.object(
          diarization.PyanNetSegmentation,
          "from_pretrained",
          return_value="loaded_seg_net",
      ) as m_seg:
        loaded_py = diar_py._ensure_segmentation_model()
        self.assertEqual(loaded_py, "loaded_seg_net")
        self.assertTrue(m_seg.called)

    # 5. [P1-4] Standardized bootstrap CI direction & CLI train/export
    synth = dataprep.generate_synthetic_dataset(num_utterances=6, seed=11)
    corp_m = diarizers.compute_corpus_metrics(
        synth["utterances"],
        hyp_spk_field="hyp_spk_oracle",
        baseline_spk_field="hyp_spk",
        bootstrap_samples=100,
    )
    self.assertEqual(
        corp_m["bootstrap_ci"]["comparison"],
        "hyp_spk_oracle - hyp_spk",
    )
    self.assertLessEqual(
        corp_m["bootstrap_ci"]["WDER"]["point_diff"], 0.0
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      sft_p = os.path.join(tmpdir, "sft.json")
      out_train = os.path.join(tmpdir, "ckpt")
      with open(sft_p, "w", encoding="utf-8") as f_sft:
        json.dump(dataprep.build_sft_dataset(synth), f_sft)
      cli.main([
          "train",
          "--train-json",
          sft_p,
          "--output-dir",
          out_train,
          "--dry-run",
      ])
      self.assertTrue(
          os.path.isfile(
              os.path.join(out_train, "training_plan_summary.json")
          )
      )
      with mock.patch(
          "diarizers.export.export_merged_safetensors",
          return_value=out_train,
      ) as m_exp:
        cli.main([
            "export",
            "--model-path",
            out_train,
            "--output-dir",
            out_train,
            "--export-gguf",
            "--llama-cpp-dir",
            os.path.join(tmpdir, "no_llama"),
        ])
        self.assertTrue(m_exp.called)

  def test_round2_review_fixes(self) -> None:
    import diarizers
    from diarizers import train
    from unittest import mock

    # 1. [P0-1 / Minor-1] Contiguous speaker re-indexing after ghost absorption
    # Speaker "2" has only 1 word in a 3-speaker recording of 41 words
    hyp_spks = ["1"] * 20 + ["2"] + ["3"] * 20
    llm_spks = ["1"] * 21 + ["3"] * 20
    gated = alignment.apply_locality_gated_speaker_transfer(
        hyp_spks, llm_spks, max_ghost_cluster_words=15
    )
    self.assertEqual(set(gated), {"1", "2"})
    self.assertEqual(gated[:21], ["1"] * 21)
    self.assertEqual(gated[21:], ["2"] * 20)

    # 2. [P0-4] DiarizersPipeline propagates use_locality_gate=False (Raw-TPST)
    words = [
        types.WordSegment(word=f"w{i}", start=float(i), end=float(i + 1))
        for i in range(30)
    ]
    turns = [
        types.SpeakerTurn(start=0.0, end=10.0, speaker="1"),
        types.SpeakerTurn(start=10.0, end=20.0, speaker="2"),
        types.SpeakerTurn(start=20.0, end=30.0, speaker="3"),
    ]
    # LLM relabels a 7-word span (indices 10..16, > max_local_span_words=5)
    llm_out_spks = ["1"] * 17 + ["2"] * 3 + ["3"] * 10
    llm_completion = alignment.create_diarized_text(
        [w.word for w in words], llm_out_spks
    )
    refiner_for_raw = llm.DiarizationLMRefiner(
        completion_fn=lambda _: llm_completion
    )
    pipe_raw = diarizers.DiarizationPipeline(
        asr=lambda _: words,
        diarizer=lambda _, num_speakers=None: turns,
        llm_refiner=refiner_for_raw,
        use_locality_gate=False,
    )
    self.assertFalse(pipe_raw.prompt_config.use_locality_gate)
    self.assertFalse(pipe_raw.llm_refiner.prompt_config.use_locality_gate)
    dt_raw = pipe_raw("dummy.wav")
    self.assertEqual([w.speaker for w in dt_raw.words], llm_out_spks)
    self.assertEqual(dt_raw.hyp_spk_llm, dt_raw.hyp_spk_llm_raw)

    # Verify default LG-TPST gates out the 7-word span in a 3-speaker recording
    refiner_for_lg = llm.DiarizationLMRefiner(
        completion_fn=lambda _: llm_completion
    )
    pipe_lg = diarizers.DiarizationPipeline(
        asr=lambda _: words,
        diarizer=lambda _, num_speakers=None: turns,
        llm_refiner=refiner_for_lg,
        use_locality_gate=True,
    )
    dt_lg = pipe_lg("dummy.wav")
    self.assertEqual(
        [w.speaker for w in dt_lg.words],
        ["1"] * 10 + ["2"] * 10 + ["3"] * 10,
    )

    # 3. [P1-1 / Minor-2] CLI --no-locality-gate & scripts/inference.py flags
    with tempfile.TemporaryDirectory() as tmpdir:
      in_j = os.path.join(tmpdir, "in.json")
      out_j = os.path.join(tmpdir, "sub", "out.json")
      with open(in_j, "w", encoding="utf-8") as f_in:
        json.dump(
            {
                "utterances": [
                    {
                        "utterance_id": "u1",
                        "hyp_text": " ".join(w.word for w in words),
                        "hyp_spk": " ".join(
                            ["1"] * 10 + ["2"] * 10 + ["3"] * 10
                        ),
                    }
                ]
            },
            f_in,
        )
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cli.main([
            "run",
            "--input-json",
            in_j,
            "--output-json",
            out_j,
            "--no-locality-gate",
        ])
      self.assertTrue(os.path.isfile(out_j))

    # 4. [P1-2 / Minor-3] train.prepare_sft_records_from_json & LoRA SFT
    with tempfile.TemporaryDirectory() as tmpdir:
      synth_u = dataprep.generate_synthetic_dataset(num_utterances=2, seed=5)
      raw_p = os.path.join(tmpdir, "raw_utts.json")
      list_p = os.path.join(tmpdir, "list_sft.json")
      with open(raw_p, "w", encoding="utf-8") as f_r:
        json.dump(synth_u, f_r)
      recs_from_dict = train.prepare_sft_records_from_json(
          raw_p, flavor="hyp2ora"
      )
      self.assertGreater(len(recs_from_dict), 0)
      with open(list_p, "w", encoding="utf-8") as f_l:
        json.dump(recs_from_dict, f_l)
      recs_from_list = train.prepare_sft_records_from_json(list_p)
      self.assertEqual(len(recs_from_list), len(recs_from_dict))

      import importlib.machinery
      import sys
      import transformers

      _ = getattr(transformers, "AutoTokenizer", None)
      _ = getattr(transformers, "AutoModelForCausalLM", None)
      _ = getattr(transformers, "Gemma4ForConditionalGeneration", None)
      _ = getattr(transformers, "TrainingArguments", None)
      tf_mod = sys.modules["transformers"]

      fake_ds_mod = mock.MagicMock()
      fake_ds_mod.__spec__ = importlib.machinery.ModuleSpec("datasets", None)
      fake_peft_mod = mock.MagicMock()
      fake_peft_mod.__spec__ = importlib.machinery.ModuleSpec("peft", None)
      fake_trl_mod = mock.MagicMock()
      fake_trl_mod.__spec__ = importlib.machinery.ModuleSpec("trl", None)

      class _FakeSFTTrainer:

        def __init__(
            self,
            model,
            train_dataset,
            args,
            dataset_text_field="text",
            max_seq_length=4096,
            tokenizer=None,
            data_collator=None,
        ):
          del (
              model,
              train_dataset,
              args,
              dataset_text_field,
              max_seq_length,
              tokenizer,
              data_collator,
          )

        def train(self):
          res = mock.MagicMock()
          res.metrics = {"train_loss": 0.123}
          return res

      fake_trl_mod.SFTTrainer = _FakeSFTTrainer
      fake_tok = mock.MagicMock()
      fake_tok.pad_token = None
      fake_tok.eos_token = "<eos>"
      fake_peft_model = mock.MagicMock()
      fake_peft_mod.get_peft_model.return_value = fake_peft_model

      out_ckpt = os.path.join(tmpdir, "lora_ckpt")
      t_cfg = train.TrainingConfig(
          model_name_or_path="google/gemma-4-E4B",
          output_dir=out_ckpt,
          max_steps=2,
      )
      with (
          mock.patch.object(
              tf_mod.AutoTokenizer,
              "from_pretrained",
              return_value=fake_tok,
          ),
          mock.patch.object(
              tf_mod.AutoModelForCausalLM,
              "from_pretrained",
              side_effect=ValueError("Gemma4Config"),
          ),
          mock.patch.object(
              tf_mod,
              "Gemma4ForConditionalGeneration",
              create=True,
          ) as m_g4_train,
          mock.patch.object(tf_mod, "TrainingArguments"),
          mock.patch.dict(
              "sys.modules",
              {
                  "datasets": fake_ds_mod,
                  "peft": fake_peft_mod,
                  "trl": fake_trl_mod,
              },
          ),
      ):
        m_g4_train.from_pretrained.return_value = mock.MagicMock()
        train_out = train.run_lora_sft_training(recs_from_dict, cfg=t_cfg)
        self.assertEqual(train_out["output_dir"], out_ckpt)
        self.assertIn("train_loss", train_out["metrics"])
        self.assertTrue(m_g4_train.from_pretrained.called)
        self.assertTrue(fake_peft_model.save_pretrained.called)

      # Also test Unsloth branch in run_lora_sft_training
      fake_unsloth = mock.MagicMock()
      fake_unsloth.__spec__ = importlib.machinery.ModuleSpec("unsloth", None)
      fake_unsloth.FastLanguageModel.from_pretrained.return_value = (
          mock.MagicMock(),
          fake_tok,
      )
      fake_unsloth.FastLanguageModel.get_peft_model.return_value = (
          fake_peft_model
      )
      t_cfg_unsloth = train.TrainingConfig(
          model_name_or_path="google/gemma-4-E4B",
          output_dir=os.path.join(tmpdir, "unsloth_ckpt"),
          use_unsloth=True,
          max_steps=1,
      )
      with (
          mock.patch.object(tf_mod, "TrainingArguments"),
          mock.patch.dict(
              "sys.modules",
              {
                  "datasets": fake_ds_mod,
                  "peft": fake_peft_mod,
                  "trl": fake_trl_mod,
                  "unsloth": fake_unsloth,
              },
          ),
      ):
        unsloth_out = train.run_lora_sft_training(
            recs_from_dict, cfg=t_cfg_unsloth
        )
        self.assertIn("train_loss", unsloth_out["metrics"])
        self.assertTrue(
            fake_unsloth.FastLanguageModel.get_peft_model.called
        )


class TestV2PowersetFlaxSpeakerAndLLM(unittest.TestCase):
  """Tests FlaxSpeaker, powerset Ward clustering, and E4B-v2/12B-v1 support."""

  def test_flaxspeaker_mel_id_and_tiny_model(self) -> None:
    from diarizers import flaxspeaker_encoder as fse

    self.assertTrue(
        fse.is_flaxspeaker_model_id("wq2012/univ_full_eres2conformer_xl")
    )
    self.assertTrue(
        fse.is_flaxspeaker_model_id("wq2012/univ_full_eres2conformer_large")
    )
    self.assertFalse(
        fse.is_flaxspeaker_model_id("speechbrain/spkrec-ecapa-voxceleb")
    )

    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    mel = fse.compute_flaxspeaker_log_mel(wav, sample_rate=sr, apply_cmvn=True)
    self.assertEqual(mel.ndim, 2)
    self.assertEqual(mel.shape[1], 80)
    self.assertTrue(np.all(np.isfinite(mel)))

    # Pure-NumPy Hybrid-PFAS similarity matrix sanity and symmetry
    rng = np.random.default_rng(7)
    raw_vecs = rng.normal(size=(4, 256 + 8 * (32 + 96))).astype(np.float32)
    sim = fse.compute_hybrid_pfas_similarity_matrix(
        raw_vecs,
        cosine_dim=256,
        num_keys=8,
        key_dim=32,
        value_dim=96,
        hybrid_alpha=0.5,
        scale_factor=5.0,
    )
    self.assertEqual(sim.shape, (4, 4))
    np.testing.assert_allclose(sim, sim.T, atol=1e-5)

    if diarization.torch is not None:
      import torch

      tiny_cfg = {
          "experiment_dict": {
              "model": {
                  "embedding_dim": 16,
                  "eres2conformer": {
                      "base_channels": 8,
                      "num_blocks": [1, 1, 1, 1],
                      "scale": 2,
                      "width_mult": 1.0,
                      "use_simam": True,
                      "use_se": True,
                      "use_aff": True,
                      "use_mfa_stage23": True,
                      "conformer_dim": 16,
                      "num_conformer_layers": 1,
                      "num_heads": 2,
                      "conv_kernel_size": 3,
                      "temporal_strides": [1, 1, 2, 2],
                  },
                  "pooling": {"pooling_type": "catp"},
              },
              "frontend": {"n_mels": 16, "sample_rate": 16000},
          }
      }
      net = fse.FlaxSpeakerERes2Conformer(tiny_cfg, atp_num_heads=2)
      net.eval()
      x = torch.randn(1, 20, 16)
      mask_clean = torch.ones(1, 20)
      x_pad = torch.cat([x, torch.randn(1, 12, 16)], dim=1)
      mask_pad = torch.cat(
          [torch.ones(1, 20), torch.zeros(1, 12)], dim=1
      )
      with torch.no_grad():
        e1 = net(x, mask=mask_clean)
        e2 = net(x_pad, mask=mask_pad)
      self.assertEqual(tuple(e1.shape), (1, 16))
      self.assertAlmostEqual(float(e1.norm().item()), 1.0, delta=1e-4)
      self.assertTrue(torch.all(torch.isfinite(e2)).item())

  def test_ward_auto_k_balanced_centering_and_em(self) -> None:
    rng = np.random.default_rng(123)
    dim = 16
    bias = np.zeros(dim, dtype=np.float32)
    bias[0] = 2.0
    c1 = np.zeros(dim, dtype=np.float32)
    c1[1] = 1.0
    c2 = np.zeros(dim, dtype=np.float32)
    c2[2] = 1.0
    c3 = np.zeros(dim, dtype=np.float32)
    c3[3] = 1.0
    # Unbalanced speaker counts (12 : 4 : 4) with strong channel bias
    pts = np.vstack([
        np.tile(c1, (12, 1)) + 0.05 * rng.normal(size=(12, dim)),
        np.tile(c2, (4, 1)) + 0.05 * rng.normal(size=(4, dim)),
        np.tile(c3, (4, 1)) + 0.05 * rng.normal(size=(4, dim)),
    ]).astype(np.float32)
    durs = np.full(20, 4.0, dtype=np.float32)

    lbl = spectral.ward_cluster_auto_k(
        pts,
        min_clusters=1,
        max_clusters=8,
        merge_threshold=0.60,
        min_cluster_weight=8.0,
        weights=durs,
    )
    self.assertEqual(len(set(lbl.tolist())), 3)
    self.assertEqual(len(set(lbl[:12].tolist())), 1)
    self.assertEqual(len(set(lbl[12:16].tolist())), 1)
    self.assertEqual(len(set(lbl[16:20].tolist())), 1)

    # Balanced centering pulls biased vectors back apart cleanly
    biased = spectral.l2_normalize_rows(pts + bias[None, :])
    raw_c, _ = spectral.compute_weighted_centroids(biased, lbl, weights=durs)
    centered = spectral.balance_center_embeddings(
        biased, biased, lbl, weights=durs, beta=1.0
    )
    cen_c, _ = spectral.compute_weighted_centroids(centered, lbl, weights=durs)
    off_raw = float((raw_c @ raw_c.T)[0, 1])
    off_cen = float((cen_c @ cen_c.T)[0, 1])
    self.assertLess(off_cen, off_raw)

    # Cosine-EM cannot-link keeps tracks in the same chunk distinct
    chunk_ids = np.array([0, 0, 1, 1], dtype=np.int32)
    em_pts = np.array([
        [0.99, 0.14, 0.0, 0.0],
        [0.95, 0.31, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float32)
    em_lbl = spectral.refine_cosine_em(
        em_pts,
        np.array([0, 1, 0, 1], dtype=np.int32),
        chunk_ids=chunk_ids,
        n_iters=3,
        enforce_cannot_link=True,
    )
    self.assertNotEqual(int(em_lbl[0]), int(em_lbl[1]))

  def test_stitch_powerset_probs_and_pipeline_integration(self) -> None:
    chunk_starts = np.array([0.0, 2.5], dtype=np.float32)
    n_ds = 100
    ml_soft = np.zeros((2, n_ds, 3), dtype=np.float32)
    # Chunk 0: local 0 active 0..5s, local 1 active 5..10s
    ml_soft[0, :50, 0] = 0.95
    ml_soft[0, 50:, 1] = 0.95
    # Chunk 1 (starts at 2.5s): permuted local indices without emb for local 0
    ml_soft[1, :25, 2] = 0.95
    ml_soft[1, 25:, 0] = 0.95
    cs_meta = np.array([
        [0.0, 0.0, 5.0],
        [0.0, 1.0, 5.0],
        [1.0, 2.0, 2.5],
    ], dtype=np.float32)
    cs_embs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    cents = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float32)
    probs, dt = diarization.stitch_powerset_probs(
        chunk_starts=chunk_starts,
        ml_soft=ml_soft,
        cs_meta=cs_meta,
        cs_embs_all=cs_embs,
        centroids=cents,
        duration_sec=12.5,
        prob_smooth_sec=0.1,
    )
    self.assertEqual(probs.shape[1], 2)
    turns = diarization.probs_to_speaker_turns(probs, dt, duration_sec=12.5)
    self.assertGreaterEqual(len(turns), 2)

    words = [
        types.WordSegment("hello", 0.5, 1.5),
        types.WordSegment("world", 3.0, 4.0),
        types.WordSegment("hi", 6.0, 7.0),
        types.WordSegment("there", 10.5, 11.5),
    ]
    spks = alignment.assign_speakers_from_probs(words, probs, dt)
    self.assertEqual(spks, ["1", "1", "2", "2"])

    class _FakeProbDiar:
      last_frame_probs = probs
      last_frame_dt = dt

      def __call__(self, audio, num_speakers=None):
        del audio, num_speakers
        return [types.SpeakerTurn(0.0, 12.5, "1")]

    pipe = pipeline.DiarizersPipeline(
        asr_backend=lambda _: words,
        diarizer_backend=_FakeProbDiar(),
    )
    res = pipe(np.zeros(16000, dtype=np.float32))
    self.assertEqual(res.hyp_spk, "1 1 2 2")

  def test_llm_gguf_resolution_unified_loader_and_alignment_guards(
      self,
  ) -> None:
    from unittest import mock
    self.assertEqual(
        llm.resolve_default_gguf_filename(
            "diarizers-community/DiarizationLM-Gemma-4-E4B-v1"
        ),
        "DiarizationLM-Gemma-4-E4B-v1-q4_k_m.gguf",
    )
    self.assertEqual(
        llm.resolve_default_gguf_filename(
            "diarizers-community/DiarizationLM-Gemma-4-E4B-v2"
        ),
        "DiarizationLM-Gemma-4-E4B-v2-q4_k_m.gguf",
    )
    self.assertEqual(
        llm.resolve_default_gguf_filename(
            "diarizers-community/DiarizationLM-Gemma-4-12B-v1"
        ),
        "DiarizationLM-Gemma-4-12B-v1-q4_k_m.gguf",
    )

    # Gemma4Unified / AutoModelForImageTextToText fallback dispatch
    fake_tf = mock.MagicMock()
    fake_tf.AutoModelForCausalLM.from_pretrained.side_effect = ValueError(
        "gemma4_unified"
    )
    fake_tf.Gemma4ForConditionalGeneration.from_pretrained.side_effect = (
        ValueError("unsupported")
    )
    fake_tf.Gemma4UnifiedForConditionalGeneration = None
    sentinel_model = object()
    fake_tf.AutoModelForImageTextToText.from_pretrained.return_value = (
        sentinel_model
    )
    loaded = llm.load_hf_diarizationlm_model(
        fake_tf,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        dtype="bf16",
    )
    self.assertIs(loaded, sentinel_model)

    # Control token stripping preserves truncation at <turn|>
    raw_comp = (
        "<|channel>thought\nplan\n<channel|>"
        "<speaker:1> hello <ctrl42>world [eod] junk <turn|> more junk"
    )
    cleaned = alignment.truncate_completion_suffix(raw_comp)
    self.assertEqual(cleaned, "<speaker:1> hello world")
    no_eod = "<speaker:1> hi there <turn|> trailing garbage"
    self.assertEqual(
        alignment.truncate_completion_suffix(no_eod), "<speaker:1> hi there"
    )

    # Multilingual non-space script tokenization (CJK + English + Thai)
    toks = alignment.tokenize_multilingual_text("hello 你好世界 hi")
    self.assertEqual(toks, ["hello", "你", "好", "世", "界", "hi"])

    # Byte-budget chunking bounds UTF-8 bytes rather than characters
    cjk_words = ["你好世界"] * 10
    cjk_spks = ["1"] * 10
    ch_bytes = alignment.UtteranceChunker(
        max_input_length=60, use_byte_budget=True
    )
    chunks = list(ch_bytes.chunk_utterance_fields(cjk_words, cjk_spks))
    self.assertGreater(len(chunks), 1)

    # Word edit-rate guard falls back cleanly when completion hallucinates
    words = ["hello", "world", "how", "are", "you", "today"]
    hyps = ["1", "1", "1", "2", "2", "2"]
    _, lg_fb = alignment.reconcile_chunk_speakers_hungarian(
        utt_words=words,
        utt_hyp_spks=hyps,
        chunk_completions=["<speaker:2> banana mango papaya kiwi apple [eod]"],
        max_chunk_word_edit_rate=0.35,
    )
    self.assertEqual(lg_fb, "1 1 1 2 2 2")

    # Verify presets exported cleanly
    import diarizers

    self.assertEqual(
        diarizers.FLAXSPEAKER_XL_PRESET.encoder_name,
        "wq2012/univ_full_eres2conformer_xl",
    )
    self.assertEqual(
        diarizers.FLAXSPEAKER_LARGE_PRESET.ward_merge_threshold, 0.70
    )
    self.assertEqual(diarizers.UNIVERSAL_AUTO_PRESET.min_clusters, 1)
    self.assertEqual(diarizers.UNIVERSAL_AUTO_PRESET.max_clusters, 10)

    # Verify llama-cpp flash_attn kwarg with graceful TypeError fallback
    fake_llama_mod = mock.MagicMock()
    calls = []

    def _fake_llama(**kwargs):
      calls.append(dict(kwargs))
      if "flash_attn" in kwargs:
        raise TypeError("unexpected keyword argument 'flash_attn'")
      return mock.MagicMock()

    fake_llama_mod.Llama = _fake_llama
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf_file:
      refiner = llm.DiarizationLMRefiner(
          model_path_or_repo=tf_file.name, backend="gguf"
      )
      with mock.patch.dict("sys.modules", {"llama_cpp": fake_llama_mod}):
        refiner._ensure_loaded()
      self.assertEqual(len(calls), 2)
      self.assertTrue(calls[0]["flash_attn"])
      self.assertNotIn("flash_attn", calls[1])

  def test_pipeline_profiles_and_auto_cpu_gguf(self) -> None:
    from unittest import mock
    import diarizers

    # 1. Profile resolution & aliases
    p_best = diarizers.resolve_pipeline_profile("best-quality")
    self.assertEqual(p_best.name, "best-quality")
    self.assertEqual(
        p_best.llm_model_or_path,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    )
    self.assertEqual(p_best.diarization, configs.FLAXSPEAKER_XL_DIAR_PRESET)
    self.assertEqual(diarizers.resolve_pipeline_profile("best"), p_best)
    self.assertEqual(diarizers.resolve_pipeline_profile("default"), p_best)
    self.assertEqual(
        diarizers.resolve_pipeline_profile("flaxspeaker"), p_best
    )

    p_max = diarizers.resolve_pipeline_profile("max")
    self.assertEqual(
        p_max.diarization, configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET
    )
    self.assertEqual(
        p_max.llm_model_or_path,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    )
    self.assertEqual(diarizers.resolve_pipeline_profile("fusion"), p_max)
    self.assertEqual(diarizers.resolve_pipeline_profile("gpu"), p_max)

    p_bal = diarizers.resolve_pipeline_profile("balanced")
    self.assertEqual(p_bal.diarization, configs.UNIVERSAL_AUTO_PRESET)
    self.assertEqual(
        p_bal.llm_model_or_path,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    )
    self.assertEqual(diarizers.resolve_pipeline_profile("ecapa-12b"), p_bal)

    p_fast = diarizers.resolve_pipeline_profile("fast")
    self.assertEqual(p_fast.diarization, configs.UNIVERSAL_AUTO_PRESET)
    self.assertEqual(
        p_fast.llm_model_or_path,
        "diarizers-community/DiarizationLM-Gemma-4-E4B-v2",
    )
    self.assertEqual(diarizers.resolve_pipeline_profile("lite"), p_fast)

    p_ac = diarizers.resolve_pipeline_profile("acoustic-only")
    self.assertIsNone(p_ac.llm_model_or_path)
    self.assertEqual(diarizers.resolve_pipeline_profile("no-llm"), p_ac)

    with self.assertRaises(ValueError):
      diarizers.resolve_pipeline_profile("unknown-profile-xyz")

    # 2. DiarizersPipeline.from_pretrained / from_profile (lazy init, 0 network)
    pipe_default = diarizers.DiarizersPipeline.from_pretrained()
    self.assertEqual(
        pipe_default.diarizer_backend.preset,
        configs.FLAXSPEAKER_XL_DIAR_PRESET,
    )
    assert pipe_default.llm_refiner is not None
    self.assertEqual(
        pipe_default.llm_refiner.model_path_or_repo,
        "diarizers-community/DiarizationLM-Gemma-4-12B-v1",
    )

    pipe_fast = diarizers.DiarizersPipeline.from_profile("fast")
    assert pipe_fast.llm_refiner is not None
    self.assertEqual(
        pipe_fast.llm_refiner.model_path_or_repo,
        "diarizers-community/DiarizationLM-Gemma-4-E4B-v2",
    )

    pipe_max = diarizers.DiarizersPipeline.from_pretrained(profile="max")
    self.assertEqual(
        pipe_max.diarizer_backend.preset,
        configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET,
    )

    pipe_bal = diarizers.DiarizersPipeline.from_pretrained(profile="balanced")
    self.assertEqual(
        pipe_bal.diarizer_backend.preset, configs.UNIVERSAL_AUTO_PRESET
    )

    pipe_ac = diarizers.DiarizersPipeline.from_pretrained(
        profile="acoustic-only"
    )
    self.assertIsNone(pipe_ac.llm_refiner)

    pipe_override_none = diarizers.DiarizersPipeline.from_pretrained(
        profile="best-quality", llm_model_or_path=None
    )
    self.assertIsNone(pipe_override_none.llm_refiner)

    # 3. backend="auto" on CPU prefers GGUF when llama_cpp is installed
    fake_llama = mock.MagicMock()
    fake_hf_hub = mock.MagicMock()
    fake_hf_hub.hf_hub_download.return_value = "/tmp/fake-e4b-v2.gguf"
    ref_auto_cpu = llm.DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-E4B-v2",
        backend="auto",
        device="cpu",
    )
    with (
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch.dict(
            "sys.modules",
            {"llama_cpp": fake_llama, "huggingface_hub": fake_hf_hub},
        ),
    ):
      ref_auto_cpu._ensure_loaded()
    fake_hf_hub.hf_hub_download.assert_called_once_with(
        repo_id="diarizers-community/DiarizationLM-Gemma-4-E4B-v2",
        filename="DiarizationLM-Gemma-4-E4B-v2-q4_k_m.gguf",
    )
    self.assertTrue(fake_llama.Llama.called)

  def test_v1_2_0_diar_models_segment_cmvn_and_dual_encoder_fusion(
      self,
  ) -> None:
    import diarizers
    from diarizers import flaxspeaker_encoder as fse

    # 1. Diarization checkpoint ID & config provenance detection
    for diar_id in (
        "wq2012/univ_full_eres2conformer_xl_diar",
        "wq2012/univ_full_eres2conformer_xl_diar_adapt",
        "wq2012/univ_full_eres2conformer_xl_diar_pfas",
        "wq2012/univ_full_eres2conformer_v2_diar",
    ):
      self.assertTrue(fse.is_flaxspeaker_model_id(diar_id))
      self.assertTrue(fse.is_flaxspeaker_diar_model_id(diar_id))

    for vox_id in (
        "wq2012/univ_full_eres2conformer_xl",
        "wq2012/univ_full_eres2conformer_v2_large",
        "wq2012/univ_full_eres2conformer_large",
    ):
      self.assertTrue(fse.is_flaxspeaker_model_id(vox_id))
      self.assertFalse(fse.is_flaxspeaker_diar_model_id(vox_id))
    self.assertFalse(
        fse.is_flaxspeaker_diar_model_id("speechbrain/spkrec-ecapa-voxceleb")
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      diar_dir = os.path.join(tmpdir, "custom_ckpt")
      os.makedirs(diar_dir, exist_ok=True)
      with open(
          os.path.join(diar_dir, "config.json"), "w", encoding="utf-8"
      ) as fh:
        json.dump(
            {
                "model_type": "flaxspeaker",
                "training_provenance": {"crop_frames": "90-220"},
            },
            fh,
        )
      self.assertTrue(fse.is_flaxspeaker_diar_model_id(diar_dir))

      vox_dir = os.path.join(tmpdir, "vox_ckpt")
      os.makedirs(vox_dir, exist_ok=True)
      with open(
          os.path.join(vox_dir, "config.json"), "w", encoding="utf-8"
      ) as fh:
        json.dump(
            {
                "model_type": "flaxspeaker",
                "training_provenance": {"crop_frames": "140-200"},
            },
            fh,
        )
      self.assertFalse(fse.is_flaxspeaker_diar_model_id(vox_dir))

    # 2. adapt_preset_for_encoder calibrates CMVN & Ward merge thresholds
    adapted_diar = diarizers.adapt_preset_for_encoder(
        configs.UNIVERSAL_AUTO_PRESET,
        "wq2012/univ_full_eres2conformer_v2_diar",
    )
    self.assertAlmostEqual(adapted_diar.ward_merge_threshold, 0.75)
    self.assertEqual(adapted_diar.flaxspeaker_cmvn_mode, "segment")
    self.assertIsNone(adapted_diar.secondary_encoder_name)

    adapted_vox = diarizers.adapt_preset_for_encoder(
        configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET,
        "wq2012/univ_full_eres2conformer_xl",
    )
    self.assertAlmostEqual(adapted_vox.ward_merge_threshold, 0.70)
    self.assertEqual(adapted_vox.flaxspeaker_cmvn_mode, "recording")
    self.assertIsNone(adapted_vox.secondary_encoder_name)

    adapted_ecapa = diarizers.adapt_preset_for_encoder(
        configs.FLAXSPEAKER_XL_DIAR_PRESET,
        "speechbrain/spkrec-ecapa-voxceleb",
    )
    self.assertAlmostEqual(adapted_ecapa.ward_merge_threshold, 0.60)

    # 3. End-to-end _run_powerset_ward segment-CMVN vs recording-CMVN & fusion
    if diarization.torch is not None:
      import torch

      class _FakeSegMod(diarization.nn.Module):

        def forward(self, wav_b):
          bsz = wav_b.shape[0]
          lp = torch.full((bsz, 589, 7), -20.0)
          # First half single-speaker 0 (class 1), second half speaker 1 (2)
          lp[:, :290, 1] = 0.0
          lp[:, 290:, 2] = 0.0
          return torch.log_softmax(lp, dim=-1)

        def to_multilabel(self, lp, soft=True):
          del soft
          probs = torch.exp(lp)
          m = torch.zeros((lp.shape[0], lp.shape[1], 3))
          m[:, :, 0] = probs[:, :, 1]
          m[:, :, 1] = probs[:, :, 2]
          return m

      class _RecordingFlaxEnc(diarization.nn.Module):
        is_flaxspeaker_encoder = True

        def __init__(self, is_diar: bool):
          super().__init__()
          self.is_diar_model = is_diar
          self.seen_means = []

        def forward(self, x, mask=None):
          for row in range(x.shape[0]):
            ln = int(mask[row].sum().item()) if mask is not None else x.shape[1]
            seg_mean = x[row, :ln].mean(dim=0).abs().max().item()
            self.seen_means.append(seg_mean)
          out = torch.zeros((x.shape[0], 8))
          for row in range(x.shape[0]):
            out[row, row % 2] = 1.0
          return out

      class _RecordingSecEnc(diarization.nn.Module):

        def __init__(self):
          super().__init__()
          self.call_rows = 0

        def forward(self, x):
          self.call_rows += int(x.shape[0])
          out = torch.zeros((x.shape[0], 6))
          for row in range(x.shape[0]):
            out[row, row % 2] = 1.0
          return out

      sr = 16000
      t = np.linspace(0, 10.0, 10 * sr, endpoint=False, dtype=np.float32)
      # Non-stationary amplitude/frequency so recording-mean != segment-mean
      wav = np.concatenate([
          0.15 * np.sin(2 * np.pi * 220.0 * t[:5 * sr]),
          0.45 * np.sin(2 * np.pi * 880.0 * t[5 * sr:]),
      ]).astype(np.float32)

      diar_enc = _RecordingFlaxEnc(is_diar=True)
      sec_enc = _RecordingSecEnc()
      d_fuse = diarization.ECAPASpectralDiarizer(
          preset=configs.FLAXSPEAKER_DIAR_ECAPA_FUSION_PRESET,
          encoder=diar_enc,
          secondary_encoder=sec_enc,
          segmentation_model=_FakeSegMod(),
      )
      turns_fuse = d_fuse(wav, num_speakers=2)
      self.assertGreaterEqual(len(turns_fuse), 2)
      self.assertGreater(len(diar_enc.seen_means), 0)
      for sm in diar_enc.seen_means:
        self.assertLess(sm, 1e-4)
      self.assertEqual(sec_enc.call_rows, len(diar_enc.seen_means))

      vox_enc = _RecordingFlaxEnc(is_diar=False)
      d_vox = diarization.ECAPASpectralDiarizer(
          preset=configs.FLAXSPEAKER_XL_PRESET,
          encoder=vox_enc,
          segmentation_model=_FakeSegMod(),
      )
      turns_vox = d_vox(wav, num_speakers=2)
      self.assertGreaterEqual(len(turns_vox), 2)
      self.assertGreater(max(vox_enc.seen_means), 1e-2)


class TestV130DerJerHybridAndForcedAlignment(unittest.TestCase):
  """Tests v1.3.0 DER/JER, overlap-aware hybrid RTTM, and Qwen3 aligner."""

  def test_der_jer_exact_metrics_and_rttm_uem(self) -> None:
    import diarizers

    self.assertEqual(diarizers.__version__, "2.0.0")

    # Ref: A=[0, 4], B=[3, 7] -> total_sec=8.0, overlap=[3, 4] (1.0s)
    ref = [
        types.SpeakerTurn(0.0, 4.0, "A"),
        types.SpeakerTurn(3.0, 7.0, "B"),
    ]
    # Identical with permuted speaker labels -> 0% DER and 0% JER
    hyp_perf = [
        types.SpeakerTurn(0.0, 4.0, "S2"),
        types.SpeakerTurn(3.0, 7.0, "S1"),
    ]
    r_perf = evaluation.evaluate_der_jer(ref, hyp_perf)
    self.assertAlmostEqual(r_perf["DER"], 0.0, places=6)
    self.assertAlmostEqual(r_perf["JER"], 0.0, places=6)
    self.assertAlmostEqual(r_perf["total_sec"], 8.0, places=6)

    # Single-speaker split at 3.5s misses 1.0s of overlap -> 12.5% Strict DER
    # Under NIST (collar=0.25, skip_overlap=True) -> 0.0% DER
    hyp_no_ov = [
        types.SpeakerTurn(0.0, 3.5, "1"),
        types.SpeakerTurn(3.5, 7.0, "2"),
    ]
    r_strict = evaluation.evaluate_der_jer(
        ref, hyp_no_ov, collar_each_side=0.0, skip_overlap=False
    )
    self.assertAlmostEqual(r_strict["miss_sec"], 1.0, places=6)
    self.assertAlmostEqual(r_strict["fa_sec"], 0.0, places=6)
    self.assertAlmostEqual(r_strict["conf_sec"], 0.0, places=6)
    self.assertAlmostEqual(r_strict["DER"], 0.125, places=6)

    r_nist = evaluation.evaluate_der_jer(
        ref, hyp_no_ov, collar_each_side=0.25, skip_overlap=True
    )
    self.assertAlmostEqual(r_nist["DER"], 0.0, places=6)
    self.assertAlmostEqual(r_nist["JER"], 0.0, places=6)

    # Confusion + FA check: ref A=[0, 4], B=[4, 8]; hyp 1=[0, 3]+[4, 5]+[8, 9]
    ref2 = [(0.0, 4.0, "A"), (4.0, 8.0, "B")]
    hyp2 = [(0.0, 3.0, "1"), (4.0, 5.0, "1"), (5.0, 8.0, "2"), (8.0, 9.0, "1")]
    r2 = evaluation.evaluate_der_jer(ref2, hyp2)
    self.assertAlmostEqual(r2["miss_sec"], 1.0, places=6)
    self.assertAlmostEqual(r2["conf_sec"], 1.0, places=6)
    self.assertAlmostEqual(r2["fa_sec"], 1.0, places=6)
    self.assertAlmostEqual(r2["DER"], 3.0 / 8.0, places=6)

    # RTTM/UEM parsing, file evaluation, and paired DER/JER bootstrap
    ref_rttm = (
        "SPEAKER rec1 1 0.000 4.000 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER rec1 1 3.000 4.000 <NA> <NA> B <NA> <NA>\n"
        "SPEAKER rec2 1 0.000 4.000 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER rec2 1 4.000 4.000 <NA> <NA> B <NA> <NA>\n"
    )
    hyp_good = (
        "SPEAKER rec1 1 0.000 4.000 <NA> <NA> 1 <NA> <NA>\n"
        "SPEAKER rec1 1 3.000 4.000 <NA> <NA> 2 <NA> <NA>\n"
        "SPEAKER rec2 1 0.000 4.000 <NA> <NA> 1 <NA> <NA>\n"
        "SPEAKER rec2 1 4.000 4.000 <NA> <NA> 2 <NA> <NA>\n"
    )
    hyp_bad = (
        "SPEAKER rec1 1 0.000 3.500 <NA> <NA> 1 <NA> <NA>\n"
        "SPEAKER rec1 1 3.500 3.500 <NA> <NA> 2 <NA> <NA>\n"
        "SPEAKER rec2 1 0.000 3.000 <NA> <NA> 1 <NA> <NA>\n"
        "SPEAKER rec2 1 4.000 4.000 <NA> <NA> 2 <NA> <NA>\n"
    )
    uem_txt = "rec1 1 0.0 7.0\nrec2 1 0.0 8.0\n"
    parsed_r = evaluation.parse_rttm(ref_rttm)
    parsed_u = evaluation.parse_uem(uem_txt)
    self.assertEqual(sorted(parsed_r.keys()), ["rec1", "rec2"])
    self.assertEqual(parsed_u["rec1"], [(0.0, 7.0)])

    res_good = evaluation.evaluate_rttm_files(ref_rttm, hyp_good, uem=uem_txt)
    res_bad = evaluation.evaluate_rttm_files(ref_rttm, hyp_bad, uem=uem_txt)
    self.assertAlmostEqual(res_good["DER(%)"], 0.0)
    self.assertGreater(res_bad["DER(%)"], 10.0)
    boot = evaluation.bootstrap_paired_der_jer_ci(
        res_good["recordings"], res_bad["recordings"], num_resamples=200
    )
    self.assertLess(boot["DER"]["point_diff"], 0.0)

  def test_two_threshold_rttm_and_margin_gated_hybrid_fusion(self) -> None:
    dt = 0.05
    n_frames = 200  # 10.0s
    probs = np.zeros((n_frames, 2), dtype=np.float32)
    # [0, 3s): strong spk0 (margin 0.85 > 0.50)
    probs[:60, 0] = 0.90
    probs[:60, 1] = 0.05
    # [3, 5s): ambiguous spk0 > spk1 (margin 0.16 <= 0.50)
    probs[60:100, 0] = 0.58
    probs[60:100, 1] = 0.42
    # [5, 6s): genuine simultaneous overlap (both >= 0.55)
    probs[100:120, 0] = 0.75
    probs[100:120, 1] = 0.65
    # [6, 10s): strong spk1
    probs[120:, 0] = 0.05
    probs[120:, 1] = 0.90

    turns_ov = diarization.probs_to_rttm_turns(
        probs, dt, duration_sec=10.0, allow_overlap=True
    )
    # Overlap region [5, 6s] must appear on BOTH speakers "1" and "2"
    spk1_at_55 = any(
        t.speaker == "1" and t.start <= 5.5 <= t.end for t in turns_ov
    )
    spk2_at_55 = any(
        t.speaker == "2" and t.start <= 5.5 <= t.end for t in turns_ov
    )
    self.assertTrue(spk1_at_55 and spk2_at_55)

    turns_no_ov = diarization.probs_to_rttm_turns(
        probs, dt, duration_sec=10.0, allow_overlap=False
    )
    # Strictly non-overlapping when allow_overlap=False
    for i in range(len(turns_no_ov)):
      for j in range(i + 1, len(turns_no_ov)):
        ti, tj = turns_no_ov[i], turns_no_ov[j]
        ov = min(ti.end, tj.end) - max(ti.start, tj.start)
        self.assertLessEqual(ov, 1e-6)

    words = [
        types.DiarizedWord("a", 0.5, 2.5, "1", "2"),  # high-conf -> gated out!
        types.DiarizedWord("b", 3.2, 4.8, "1", "2"),  # low-margin -> swapped!
        types.DiarizedWord("c", 5.2, 5.8, "1", "2"),  # overlap -> preserved!
        types.DiarizedWord("d", 7.0, 9.0, "2", "2"),
    ]
    fused = alignment.fuse_frame_probs_with_llm(
        probs,
        frame_dt=dt,
        words=words,
        acoustic_spks=[w.acoustic_speaker for w in words],
        llm_spks=[w.speaker for w in words],
        speaker_to_col={"1": 0, "2": 1},
        max_margin=0.50,
    )
    # High-confidence [0.5, 2.5] MUST NOT be swapped
    self.assertGreater(float(fused[30, 0]), 0.85)
    self.assertLess(float(fused[30, 1]), 0.10)
    # Low-margin [3.2, 4.8] MUST be swapped from spk0 -> spk1
    self.assertGreater(float(fused[80, 1]), float(fused[80, 0]))
    # Simultaneous overlap [5.2, 5.8] MUST stay active on both channels
    self.assertGreaterEqual(float(fused[110, 0]), 0.649)
    self.assertGreaterEqual(float(fused[110, 1]), 0.649)

    # DiarizedTranscript.to_rttm modes & backward-compatible word fallback
    tr = types.DiarizedTranscript(
        utterance_id="rec_test",
        words=words,
        hyp_text="a b c d",
        hyp_spk="1 1 1 2",
        hyp_spk_llm_raw="2 2 2 2",
        hyp_spk_llm="2 2 2 2",
        diarized_before_llm="<speaker:1> a b c <speaker:2> d",
        diarized_after_llm="<speaker:2> a b c d",
        duration_sec=10.0,
        frame_probs=probs,
        frame_dt=dt,
        speaker_to_col={"1": 0, "2": 1},
    )
    rttm_auto = tr.to_rttm()
    rttm_hyb = tr.to_rttm(mode="hybrid")
    rttm_ac = tr.to_rttm(mode="acoustic")
    rttm_w = tr.to_rttm(mode="words")
    self.assertEqual(rttm_auto, rttm_hyb)
    self.assertNotEqual(rttm_hyb, rttm_ac)
    self.assertIn("SPEAKER rec_test", rttm_w)

    # Without frame_probs, mode="auto" cleanly falls back to words
    tr_no_p = types.DiarizedTranscript(
        utterance_id="rec_words",
        words=words,
        hyp_text="a b c d",
        hyp_spk="1 1 1 2",
        hyp_spk_llm_raw="2 2 2 2",
        hyp_spk_llm="2 2 2 2",
        diarized_before_llm="",
        diarized_after_llm="",
    )
    self.assertEqual(tr_no_p.to_rttm(), tr_no_p.to_rttm(mode="words"))

  def test_forced_alignment_chunks_reconcile_and_backends(self) -> None:
    from unittest import mock
    from diarizers import forced_alignment as fa

    # 1. Language normalization
    self.assertEqual(fa.normalize_aligner_language("en", "transformers"),
                     "English")
    self.assertEqual(fa.normalize_aligner_language("English", "audiocpp"),
                     "en")
    self.assertEqual(fa.normalize_aligner_language("zh", "transformers"),
                     "Chinese")

    # 2. Chunk planning along pauses
    long_words = []
    t_cur = 0.0
    for i in range(90):
      long_words.append(types.WordSegment(f"w{i}", t_cur, t_cur + 0.4))
      t_cur += 2.5 if i in (29, 59) else 0.5
    chunks = fa.plan_alignment_chunks(
        long_words, duration_sec=t_cur + 1.0, target_sec=25.0, max_sec=40.0
    )
    self.assertGreaterEqual(len(chunks), 2)
    self.assertEqual(chunks[0]["word_start_idx"], 0)
    self.assertEqual(chunks[-1]["word_end_idx"], len(long_words))

    # 3a. Reconciliation: sub-token split merge ("2024" -> "20" + "24")
    orig_split = [
        types.WordSegment("hello", 0.0, 0.5),
        types.WordSegment("2024", 0.5, 1.0),
        types.WordSegment("world", 1.5, 2.0),
    ]
    aligned_split = [
        {"word": "hello", "start_sample": 1600, "end_sample": 6400},
        {"word": "20", "start_sample": 8000, "end_sample": 11200},
        {"word": "24", "start_sample": 11200, "end_sample": 14400},
        {"word": "world", "start_sample": 24000, "end_sample": 30400},
    ]
    rec_s, n_ms = fa.reconcile_word_timestamps(
        orig_split, aligned_split, audio_start_sec=10.0, audio_end_sec=14.0
    )
    self.assertEqual([w.word for w in rec_s], ["hello", "2024", "world"])
    self.assertEqual(n_ms, 3)
    self.assertAlmostEqual(rec_s[0].start, 10.1, places=3)
    self.assertAlmostEqual(rec_s[1].start, 10.5, places=3)
    self.assertAlmostEqual(rec_s[1].end, 10.9, places=3)
    self.assertAlmostEqual(rec_s[2].start, 11.5, places=3)

    # 3b. Reconciliation: unmatched word smoothly interpolated between anchors
    orig = [
        types.WordSegment("hello", 0.0, 0.5),
        types.WordSegment("missing", 0.5, 1.0),
        types.WordSegment("world", 1.5, 2.0),
    ]
    aligned_raw = [
        {"word": "hello", "start_sample": 1600, "end_sample": 6400},
        {"word": "world", "start_sample": 24000, "end_sample": 30400},
    ]
    rec, n_m = fa.reconcile_word_timestamps(
        orig, aligned_raw, audio_start_sec=10.0, audio_end_sec=14.0
    )
    self.assertEqual([w.word for w in rec], ["hello", "missing", "world"])
    self.assertEqual(n_m, 2)
    self.assertAlmostEqual(rec[0].end, 10.4, places=3)
    self.assertAlmostEqual(rec[1].start, 10.4, places=3)
    self.assertAlmostEqual(rec[1].end, 11.5, places=3)
    self.assertAlmostEqual(rec[2].start, 11.5, places=3)

    # 4. Graceful fallback when neither runtime is installed (strict=False)
    wav = np.zeros(32000, dtype=np.float32)
    al_soft = fa.Qwen3ForcedAligner(strict=False)
    with (
        mock.patch.object(al_soft, "_find_audiocpp_cli", return_value=None),
        mock.patch.object(al_soft, "_has_qwen_asr", return_value=False),
        warnings.catch_warnings(record=True) as caught,
    ):
      warnings.simplefilter("always")
      out_fb = al_soft((wav, 16000), orig)
    self.assertFalse(al_soft.last_alignment_applied)
    self.assertEqual(out_fb, orig)
    self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    # strict=True raises ImportError when unavailable
    al_strict = fa.Qwen3ForcedAligner(strict=True)
    with (
        mock.patch.object(al_strict, "_find_audiocpp_cli", return_value=None),
        mock.patch.object(al_strict, "_has_qwen_asr", return_value=False),
    ):
      with self.assertRaises(ImportError):
        al_strict((wav, 16000), orig)

    # 5. Mocked audiocpp backend execution
    fake_proc = mock.MagicMock()
    fake_proc.returncode = 0
    fake_proc.stdout = (
        "request_index=0\n"
        'word_timestamps=[{"word":"hello","start_sample":3200,'
        '"end_sample":8000},{"word":"world","start_sample":16000,'
        '"end_sample":24000}]\n'
    )
    fake_proc.stderr = ""
    al_cpp = fa.AudioCppForcedAligner(
        gguf_path="/tmp/fake.gguf", audiocpp_cli_path="/tmp/fake_cli"
    )
    two_w = [
        types.WordSegment("hello", 0.0, 0.8),
        types.WordSegment("world", 0.8, 1.8),
    ]
    with (
        mock.patch.object(
            al_cpp, "_find_audiocpp_cli", return_value="/tmp/fake_cli"
        ),
        mock.patch.object(
            al_cpp, "_resolve_gguf_path", return_value="/tmp/fake.gguf"
        ),
        mock.patch("subprocess.run", return_value=fake_proc) as m_sub,
    ):
      out_cpp = al_cpp((wav, 16000), two_w)
    self.assertTrue(m_sub.called)
    self.assertTrue(al_cpp.last_alignment_applied)
    self.assertAlmostEqual(al_cpp.last_matched_fraction, 1.0)
    self.assertAlmostEqual(out_cpp[0].start, 0.2, places=3)
    self.assertAlmostEqual(out_cpp[1].start, 1.0, places=3)

    # 6. Mocked transformers (qwen_asr) backend execution
    class _FakeItem:

      def __init__(self, text, start_time, end_time):
        self.text = text
        self.start_time = start_time
        self.end_time = end_time

    fake_tf_model = mock.MagicMock()
    fake_tf_model.align.return_value = [
        [_FakeItem("hello", 0.25, 0.60), _FakeItem("world", 1.10, 1.65)]
    ]
    al_tf = fa.Qwen3ForcedAligner(backend="transformers", language="en")
    with (
        mock.patch.object(al_tf, "_has_qwen_asr", return_value=True),
        mock.patch.object(
            al_tf, "_ensure_transformers_model", return_value=fake_tf_model
        ),
    ):
      out_tf = al_tf((wav, 16000), two_w)
    self.assertTrue(al_tf.last_alignment_applied)
    self.assertAlmostEqual(out_tf[0].start, 0.25, places=3)
    self.assertAlmostEqual(out_tf[1].start, 1.10, places=3)

  def test_v1_3_0_profile_defaults_pipeline_routing_and_cli_der(self) -> None:
    import diarizers
    from diarizers import forced_alignment as fa

    # 1. Profile defaults: aligner ON for best-quality/max/balanced, OFF others
    for pname in ("best-quality", "max", "balanced"):
      prof = diarizers.resolve_pipeline_profile(pname)
      self.assertEqual(prof.word_aligner, configs.DEFAULT_FORCED_ALIGNER_MODEL)
      pipe_p = diarizers.DiarizersPipeline.from_pretrained(profile=pname)
      self.assertIsInstance(pipe_p.word_aligner, fa.Qwen3ForcedAligner)
      self.assertFalse(pipe_p.word_aligner.strict)

    for pname in ("fast", "acoustic-only"):
      prof = diarizers.resolve_pipeline_profile(pname)
      self.assertIsNone(prof.word_aligner)
      pipe_p = diarizers.DiarizersPipeline.from_pretrained(profile=pname)
      self.assertIsNone(pipe_p.word_aligner)

    # Explicit overrides
    pipe_off = diarizers.DiarizersPipeline.from_pretrained(
        profile="best-quality", word_aligner=None
    )
    self.assertIsNone(pipe_off.word_aligner)
    pipe_on = diarizers.DiarizersPipeline.from_pretrained(
        profile="fast", word_aligner="qwen3"
    )
    self.assertIsInstance(pipe_on.word_aligner, fa.Qwen3ForcedAligner)
    self.assertTrue(pipe_on.word_aligner.strict)

    # 2. Stage 3 selects raw_probs when forced aligner ran, smoothed otherwise
    raw_p = np.zeros((40, 2), dtype=np.float32)
    raw_p[:20, 0] = 0.90
    raw_p[20:, 1] = 0.90
    # Deliberately inverted smoothed probs to verify which matrix was chosen
    smooth_p = np.zeros((40, 2), dtype=np.float32)
    smooth_p[:20, 1] = 0.90
    smooth_p[20:, 0] = 0.90

    class _DualProbDiar:
      last_raw_frame_probs = raw_p
      last_frame_probs = smooth_p
      last_frame_dt = 0.1
      last_duration_sec = 4.0

      def __call__(self, audio, num_speakers=None):
        del audio, num_speakers
        return [types.SpeakerTurn(0.0, 4.0, "1")]

    words = [
        types.WordSegment("hello", 0.2, 1.0),
        types.WordSegment("world", 2.2, 3.0),
    ]

    class _FakeAligner:
      last_alignment_applied = True

      def __call__(self, audio, ws):
        del audio
        return list(ws)

    pipe_aligned = pipeline.DiarizersPipeline(
        asr_backend=lambda _: words,
        word_aligner=_FakeAligner(),
        diarizer_backend=_DualProbDiar(),
    )
    tr_aligned = pipe_aligned(np.zeros(16000, dtype=np.float32))
    self.assertEqual(tr_aligned.word_timestamps_source, "qwen3_forced_aligner")
    # raw_p assigns "hello" -> col 0 ("1") and "world" -> col 1 ("2")
    self.assertEqual(tr_aligned.speaker_to_col, {"1": 0, "2": 1})
    self.assertEqual(tr_aligned.hyp_spk, "1 2")

    pipe_unaligned = pipeline.DiarizersPipeline(
        asr_backend=lambda _: words,
        word_aligner=None,
        diarizer_backend=_DualProbDiar(),
    )
    tr_unaligned = pipe_unaligned(np.zeros(16000, dtype=np.float32))
    self.assertEqual(tr_unaligned.word_timestamps_source, "asr")
    # smooth_p assigns "hello" -> col 1 ("1") and "world" -> col 0 ("2")
    self.assertEqual(tr_unaligned.speaker_to_col, {"1": 1, "2": 0})
    self.assertEqual(tr_unaligned.hyp_spk, "1 2")

    # 3. CLI `evaluate --ref-rttm --hyp-rttm` DER/JER command
    with tempfile.TemporaryDirectory() as tmpdir:
      ref_p = os.path.join(tmpdir, "ref.rttm")
      hyp_p = os.path.join(tmpdir, "hyp.rttm")
      out_p = os.path.join(tmpdir, "der.json")
      with open(ref_p, "w", encoding="utf-8") as f:
        f.write(
            "SPEAKER u1 1 0.000 4.000 <NA> <NA> A <NA> <NA>\n"
            "SPEAKER u1 1 3.000 4.000 <NA> <NA> B <NA> <NA>\n"
        )
      with open(hyp_p, "w", encoding="utf-8") as f:
        f.write(
            "SPEAKER u1 1 0.000 3.500 <NA> <NA> 1 <NA> <NA>\n"
            "SPEAKER u1 1 3.500 3.500 <NA> <NA> 2 <NA> <NA>\n"
        )
      cli.main([
          "evaluate",
          "--ref-rttm",
          ref_p,
          "--hyp-rttm",
          hyp_p,
          "--output-json",
          out_p,
      ])
      with open(out_p, "r", encoding="utf-8") as f:
        der_rep = json.load(f)
      self.assertAlmostEqual(der_rep["DER(%)"], 12.5)
      self.assertEqual(der_rep["NumRecordings"], 1)


class TestV140UsabilityMultilingualAdaptersAndQuantization(unittest.TestCase):
  """Tests v1.4.0 display text, audio decoding, multilingual, adapters, GPU."""

  def test_dual_track_display_text_and_multilingual_tokenization(self) -> None:
    import diarizers
    from diarizers import forced_alignment as fa

    # 1. English dual-track tokenization preserves case & punctuation
    en_pairs = alignment.tokenize_with_display(
        "Hello, World! Don't stop...", split_hyphens=True
    )
    self.assertEqual(
        [n for n, _ in en_pairs], ["hello", "world", "dont", "stop"]
    )
    self.assertEqual(
        [d for _, d in en_pairs], ["Hello,", "World!", "Don't", "stop..."]
    )

    # 2. Chinese, Japanese, and code-switched tokenization + joining
    zh_pairs = alignment.tokenize_with_display("你好，世界！欢迎来到 AI 会议。")
    self.assertEqual(
        [n for n, _ in zh_pairs],
        ["你", "好", "世", "界", "欢", "迎", "来", "到", "ai", "会", "议"],
    )
    self.assertEqual(
        types.join_display_words([d for _, d in zh_pairs]),
        "你好，世界！欢迎来到 AI 会议。",
    )

    q_pairs = alignment.tokenize_with_display('“你好” (world)!')
    self.assertEqual([n for n, _ in q_pairs], ["你", "好", "world"])
    self.assertEqual(
        types.join_display_words([d for _, d in q_pairs]), "“你好” (world)!"
    )

    # 3. DiarizedTranscript preserve_punctuation=True vs False + JSON
    d_words = [
        types.DiarizedWord(
            "hello", 0.0, 0.5, "1", "1", display_word="Hello,",
            acoustic_confidence=0.95, second_best_speaker="2",
            second_best_confidence=0.05,
        ),
        types.DiarizedWord(
            "laura", 0.5, 1.0, "1", "1", display_word="Laura!",
            acoustic_confidence=0.98,
        ),
        types.DiarizedWord(
            "hi", 1.2, 1.6, "2", "2", display_word="Hi.",
            acoustic_confidence=0.92,
        ),
    ]
    dt = types.DiarizedTranscript(
        utterance_id="punct_01",
        words=d_words,
        hyp_text="hello laura hi",
        hyp_spk="1 1 2",
        hyp_spk_llm_raw="1 1 2",
        hyp_spk_llm="1 1 2",
        diarized_before_llm="<speaker:1> hello laura <speaker:2> hi",
        diarized_after_llm="<speaker:1> hello laura <speaker:2> hi",
        language="en",
    )
    self.assertEqual(
        dt.to_text(preserve_punctuation=True),
        "<speaker:1> Hello, Laura! <speaker:2> Hi.",
    )
    self.assertEqual(
        dt.to_text(preserve_punctuation=False),
        "<speaker:1> hello laura <speaker:2> hi",
    )
    self.assertEqual(
        dt.word_list(preserve_punctuation=True), ["Hello,", "Laura!", "Hi."]
    )
    self.assertIn("[Speaker 1] Hello, Laura!", dt.to_srt())
    self.assertIn("<v Speaker 2>Hi.", dt.to_vtt())
    js = dt.to_dict()
    self.assertEqual(js["language"], "en")
    self.assertEqual(
        js["diarized_text"], "<speaker:1> Hello, Laura! <speaker:2> Hi."
    )
    self.assertEqual(js["words"][0]["display_word"], "Hello,")
    self.assertAlmostEqual(js["words"][0]["acoustic_confidence"], 0.95)
    self.assertEqual(js["words"][0]["second_best_speaker"], "2")

    # 4. Forced alignment preserves display_word & expands multi-char JA tokens
    ja_orig = [
        types.WordSegment(ch, i * 0.2, (i + 1) * 0.2, display_word=ch)
        for i, ch in enumerate(["こ", "ん", "に", "ち", "は", "会", "議"])
    ]
    ja_orig[-1].display_word = "議。"
    ja_aligned = [
        {"word": "こんにちは", "start_sample": 1600, "end_sample": 17600},
        {"word": "会議", "start_sample": 17600, "end_sample": 24000},
    ]
    rec_ja, n_m = fa.reconcile_word_timestamps(
        ja_orig, ja_aligned, audio_start_sec=0.0, audio_end_sec=2.0
    )
    self.assertEqual(n_m, 7)
    self.assertEqual([w.word for w in rec_ja], [w.word for w in ja_orig])
    self.assertEqual(rec_ja[-1].display_word, "議。")
    self.assertAlmostEqual(rec_ja[0].start, 0.1, places=3)
    self.assertAlmostEqual(rec_ja[-1].end, 1.5, places=3)
    self.assertIs(
        diarizers.tokenize_with_display, alignment.tokenize_with_display
    )

  def test_universal_audio_decoding_and_edge_cases(self) -> None:
    import pathlib
    import shutil
    from unittest import mock

    # 1. FileNotFoundError on missing path
    with self.assertRaises(FileNotFoundError):
      diarization.load_audio_16k("/tmp/nonexistent_diarizers_file_xyz.mp3")

    # 2. Channels-first (2, 1600) & channels-last (1600, 2) + NaN sanitization
    sr = 16000
    t = np.linspace(0, 0.2, 3200, endpoint=False, dtype=np.float32)
    ch1 = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    ch2 = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    cf = np.stack([ch1, ch2], axis=0)
    cl = np.stack([ch1, ch2], axis=1)
    m_cf = diarization.load_audio_16k((cf, sr), target_sr=sr)
    m_cl = diarization.load_audio_16k((cl, sr), target_sr=sr)
    self.assertEqual(len(m_cf), 3200)
    np.testing.assert_allclose(m_cf, m_cl, atol=1e-6)

    dirty = np.array([0.1, np.nan, np.inf, -np.inf], dtype=np.float32)
    clean = diarization.load_audio_16k((dirty, sr), target_sr=sr)
    self.assertTrue(np.all(np.isfinite(clean)))

    # 3. PathLike + stdlib wave fallback + mocked ffmpeg pipe fallback
    with tempfile.TemporaryDirectory() as tmpdir:
      wav_p = pathlib.Path(tmpdir) / "tone.wav"
      from diarizers import forced_alignment as fa

      fa._write_wav_int16(str(wav_p), ch1, sr=sr)
      loaded_path = diarization.load_audio_16k(wav_p, target_sr=sr)
      self.assertEqual(len(loaded_path), 3200)

      # Force stdlib wave path (soundfile=None, ffmpeg=None, av=None, ta=None)
      with (
          mock.patch.object(diarization, "sf", None),
          mock.patch.object(
              diarization, "_decode_audio_ffmpeg", return_value=None
          ),
          mock.patch.object(
              diarization, "_decode_audio_pyav", return_value=None
          ),
          mock.patch.object(
              diarization, "_decode_audio_torchaudio", return_value=None
          ),
      ):
        w_fallback = diarization.load_audio_16k(wav_p, target_sr=sr)
        self.assertEqual(len(w_fallback), 3200)

      # Mock ffmpeg fallback on fake .m4a file when soundfile raises
      fake_m4a = pathlib.Path(tmpdir) / "clip.m4a"
      fake_m4a.write_bytes(b"FAKE_M4A_DATA")
      fake_pcm = np.full((1600,), 0.25, dtype=np.float32).tobytes()
      fake_proc = mock.MagicMock(returncode=0, stdout=fake_pcm, stderr=b"")
      with (
          mock.patch.object(diarization, "sf", None),
          mock.patch.object(shutil, "which", return_value="/usr/bin/ffmpeg"),
          mock.patch("subprocess.run", return_value=fake_proc) as m_run,
      ):
        ff_out = diarization.load_audio_16k(fake_m4a, target_sr=16000)
        self.assertTrue(m_run.called)
        self.assertEqual(len(ff_out), 1600)
        np.testing.assert_allclose(ff_out, 0.25, atol=1e-6)

      # All decoders fail -> RuntimeError
      with (
          mock.patch.object(diarization, "sf", None),
          mock.patch.object(
              diarization, "_decode_audio_ffmpeg", return_value=None
          ),
          mock.patch.object(
              diarization, "_decode_audio_pyav", return_value=None
          ),
          mock.patch.object(
              diarization, "_decode_audio_torchaudio", return_value=None
          ),
      ):
        with self.assertRaises(RuntimeError):
          diarization.load_audio_16k(fake_m4a, target_sr=16000)

    # 4. Ultra-short 20ms clip through ECAPA Conv1dSame (no reflect crash)
    if diarization.torch is not None:
      ecapa = diarization.SpeechBrainECAPATDNN(in_mels=80, emb_dim=192)
      ecapa.eval()
      tiny_fbank = diarization.torch.zeros((1, 2, 80))
      with diarization.torch.no_grad():
        emb = ecapa(tiny_fbank)
      self.assertEqual(tuple(emb.shape), (1, 192))

  def test_faster_whisper_auto_language_confidence_and_single_decode(
      self,
  ) -> None:
    from unittest import mock
    import diarizers
    from diarizers import forced_alignment as fa

    # 1. FasterWhisper model alias resolution & device/compute resolution
    self.assertEqual(
        asr.resolve_faster_whisper_model("openai/whisper-large-v3-turbo"),
        "turbo",
    )
    self.assertEqual(
        asr.resolve_faster_whisper_model("openai/whisper-base.en"), "base.en"
    )
    fw = asr.FasterWhisperWordASR(
        "openai/whisper-large-v3-turbo", device="cpu", language="auto"
    )
    self.assertIsNone(fw.language)
    self.assertEqual(fw._resolve_device_and_compute(), ("cpu", 0, "int8"))
    fw_cuda = asr.FasterWhisperWordASR(
        "openai/whisper-large-v3-turbo", device="cuda:1"
    )
    self.assertEqual(
        fw_cuda._resolve_device_and_compute(), ("cuda", 1, "float16")
    )

    # 2. Mocked faster-whisper execution (word timestamps + CJK split + lang)
    class _FWWord:

      def __init__(self, word, start, end, prob=0.95):
        self.word = word
        self.start = start
        self.end = end
        self.probability = prob

    class _FWSeg:

      def __init__(self, words, text="", start=0.0, end=2.0):
        self.words = words
        self.text = text
        self.start = start
        self.end = end

    class _FWInfo:
      language = "zh"
      language_probability = 0.99

    fake_fw_model = mock.MagicMock()
    fake_fw_model.transcribe.return_value = (
        [
            _FWSeg([
                _FWWord("你好，", 0.0, 0.8, 0.97),
                _FWWord("Python!", 0.9, 1.5, 0.91),
            ])
        ],
        _FWInfo(),
    )
    fw.model = fake_fw_model
    fw_words = fw(np.zeros(32000, dtype=np.float32))
    self.assertEqual(fw.last_detected_language, "zh")
    self.assertAlmostEqual(fw.last_detected_language_probability or 0.0, 0.99)
    self.assertEqual([w.word for w in fw_words], ["你", "好", "python"])
    self.assertEqual([w.display_text for w in fw_words], ["你", "好，", "Python!"])
    self.assertAlmostEqual(fw_words[2].confidence or 0.0, 0.91)

    # 3. Pipeline.from_pretrained asr_backend routing
    with mock.patch("importlib.util.find_spec", return_value=object()):
      p_auto_fw = diarizers.DiarizersPipeline.from_pretrained(
          profile="acoustic-only", asr_backend="auto"
      )
      self.assertIsInstance(p_auto_fw.asr_backend, asr.FasterWhisperWordASR)

    p_tf = diarizers.DiarizersPipeline.from_pretrained(
        profile="acoustic-only", asr_backend="transformers"
    )
    self.assertIsInstance(p_tf.asr_backend, asr.WhisperWordASR)
    with self.assertRaises(ValueError):
      diarizers.DiarizersPipeline.from_pretrained(
          profile="acoustic-only", asr_backend="invalid_engine"
      )

    # 4. WhisperWordASR detect_language + Pipeline propagation + confidence
    class _FakeInputs:
      input_features = np.zeros((1, 80, 3000), dtype=np.float32)
      attention_mask = np.ones((1, 3000), dtype=np.int32)

    class _FakeTok:

      def convert_ids_to_tokens(self, ids):
        del ids
        return ["<|zh|>"]

    class _FakeProc:
      tokenizer = _FakeTok()

      def __call__(self, *args, **kwargs):
        del args, kwargs
        return _FakeInputs()

      def batch_decode(self, *args, **kwargs):
        del args, kwargs
        return ["<|0.00|>你好，世界！<|2.00|>"]

    class _FakeGenCfg:
      is_multilingual = True

    class _FakeWhisperModel:
      generation_config = _FakeGenCfg()

      def detect_language(self, feats):
        del feats
        return np.array([50260])

      def generate(self, *args, **kwargs):
        self.last_kwargs = dict(kwargs)
        return [[1, 2, 3]]

    w_asr = asr.WhisperWordASR(
        "openai/whisper-large-v3-turbo", language=None
    )
    w_asr.processor = _FakeProc()
    w_asr.model = _FakeWhisperModel()

    seen_align_langs = []

    class _CapturingAligner(fa.Qwen3ForcedAligner):

      def __call__(self, audio_input, words, language=None):
        seen_align_langs.append(language)
        self.last_alignment_applied = True
        return list(words)

    probs = np.zeros((40, 2), dtype=np.float32)
    probs[:20, 0] = 0.85
    probs[:20, 1] = 0.15
    probs[20:, 0] = 0.10
    probs[20:, 1] = 0.90

    class _ProbDiar:
      accepts_waveform_array = True
      last_raw_frame_probs = probs
      last_frame_probs = probs
      last_frame_dt = 0.05
      last_duration_sec = 2.0

      def __call__(self, audio, num_speakers=None):
        del audio, num_speakers
        return [types.SpeakerTurn(0.0, 2.0, "1")]

    with tempfile.TemporaryDirectory() as tmpdir:
      wav_p = os.path.join(tmpdir, "zh.wav")
      fa._write_wav_int16(wav_p, np.zeros(32000, dtype=np.float32), sr=16000)
      orig_loader = diarization.load_audio_16k
      call_cnt = [0]

      def _counting_loader(inp, target_sr=16000):
        if isinstance(inp, (str, os.PathLike)):
          call_cnt[0] += 1
        return orig_loader(inp, target_sr=target_sr)

      pipe = pipeline.DiarizersPipeline(
          asr_backend=w_asr,
          word_aligner=_CapturingAligner(language=None),
          diarizer_backend=_ProbDiar(),
      )
      with mock.patch.object(
          diarization, "load_audio_16k", side_effect=_counting_loader
      ):
        tr = pipe(wav_p, utterance_id="zh_prop")

      # Single-decode verification: file path read only ONCE for 3 stages!
      self.assertEqual(call_cnt[0], 1)
      self.assertEqual(tr.language, "zh")
      self.assertEqual(seen_align_langs, ["zh"])
      self.assertEqual(tr.hyp_text, "你 好 世 界")
      self.assertEqual(tr.to_text(), "<speaker:1> 你好， <speaker:2> 世界！")
      self.assertAlmostEqual(tr.words[0].acoustic_confidence or 0.0, 0.85, 2)
      self.assertEqual(tr.words[0].second_best_speaker, "2")
      self.assertAlmostEqual(
          tr.words[0].second_best_confidence or 0.0, 0.15, 2
      )

  def test_adapters_whisperx_pyannote_rttm_and_cli_refine(self) -> None:
    from unittest import mock
    import diarizers

    def _mock_llm(prompt: str) -> str:
      del prompt
      return (
          "<speaker:1> hello laura how are you "
          "<speaker:2> hi tom great thanks [eod]"
      )

    refiner = llm.DiarizationLMRefiner(completion_fn=_mock_llm)

    # 1. refine_whisperx: preserves punctuation, scores, timestamps, splits
    wx_in = {
        "language": "en",
        "segments": [{
            "start": 0.0,
            "end": 5.0,
            "speaker": "SPEAKER_00",
            "text": "Hello, Laura! How are you? Hi, Tom — great, thanks!",
            "words": [
                {"word": "Hello,", "start": 0.0, "end": 0.4, "score": 0.99,
                 "speaker": "SPEAKER_00"},
                {"word": "Laura!", "start": 0.4, "end": 0.9, "score": 0.97,
                 "speaker": "SPEAKER_00"},
                {"word": "How", "start": 0.9, "end": 1.2, "score": 0.95,
                 "speaker": "SPEAKER_00"},
                {"word": "are", "start": 1.2, "end": 1.5, "score": 0.96,
                 "speaker": "SPEAKER_00"},
                {"word": "you?", "start": 1.5, "end": 1.9, "score": 0.98,
                 "speaker": "SPEAKER_00"},
                {"word": "Hi,", "start": 2.2, "end": 2.5, "score": 0.95,
                 "speaker": "SPEAKER_00"},
                {"word": "Tom", "start": 2.5, "end": 2.9, "score": 0.94,
                 "speaker": "SPEAKER_00"},
                {"word": "—", "start": 2.9, "end": 3.0, "score": 0.80,
                 "speaker": "SPEAKER_00"},
                {"word": "great,", "start": 3.0, "end": 3.6, "score": 0.96,
                 "speaker": "SPEAKER_01"},
                {"word": "thanks!", "start": 3.6, "end": 4.2, "score": 0.99,
                 "speaker": "SPEAKER_01"},
            ],
        }],
        "word_segments": [],
    }
    wx_out = diarizers.refine_whisperx(
        wx_in,
        refiner=refiner,
        split_segments_on_speaker_change=True,
    )
    # Input dict untouched when in_place=False
    self.assertEqual(len(wx_in["segments"]), 1)
    self.assertEqual(len(wx_out["segments"]), 2)
    self.assertEqual(wx_out["segments"][0]["speaker"], "SPEAKER_00")
    self.assertEqual(wx_out["segments"][1]["speaker"], "SPEAKER_01")
    self.assertEqual(
        wx_out["segments"][0]["text"], "Hello, Laura! How are you?"
    )
    self.assertEqual(wx_out["segments"][1]["text"], "Hi, Tom — great, thanks!")
    self.assertEqual(wx_out["segments"][1]["words"][0]["acoustic_speaker"],
                     "SPEAKER_00")
    self.assertAlmostEqual(wx_out["segments"][0]["words"][0]["score"], 0.99)
    self.assertEqual(wx_out["diarizers_meta"]["relabeled_words"], 2)
    self.assertEqual(len(wx_out["word_segments"]), 10)

    # 2. refine_pyannote with duck-typed pyannote.core.Annotation
    class _FakeSeg:

      def __init__(self, s, e):
        self.start = s
        self.end = e

    class _FakeAnnotation:
      uri = "call_99"

      def itertracks(self, yield_label=False):
        del yield_label
        yield _FakeSeg(0.0, 2.95), "t0", "SPEAKER_00"
        yield _FakeSeg(2.95, 5.0), "t1", "SPEAKER_01"

    tr_py = diarizers.refine_pyannote(
        _FakeAnnotation(), wx_in, refiner=refiner
    )
    self.assertEqual(tr_py.utterance_id, "call_99")
    self.assertEqual(
        tr_py.to_text(),
        "<speaker:1> Hello, Laura! How are you? "
        "<speaker:2> Hi, Tom — great, thanks!",
    )

    # 3. refine_rttm + CLI `diarizers refine`
    with tempfile.TemporaryDirectory() as tmpdir:
      rttm_p = os.path.join(tmpdir, "in.rttm")
      wx_p = os.path.join(tmpdir, "wx.json")
      out_wx_p = os.path.join(tmpdir, "out_wx.json")
      out_rttm_p = os.path.join(tmpdir, "out.rttm")
      out_srt_p = os.path.join(tmpdir, "out.srt")
      with open(rttm_p, "w", encoding="utf-8") as f:
        f.write(
            "SPEAKER call_99 1 0.000 2.950 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
            "SPEAKER call_99 1 2.950 2.050 <NA> <NA> SPEAKER_01 <NA> <NA>\n"
        )
      with open(wx_p, "w", encoding="utf-8") as f:
        json.dump(wx_in, f)

      tr_rttm = diarizers.refine_rttm(rttm_p, wx_in, refiner=refiner)
      self.assertEqual(tr_rttm.utterance_id, "call_99")
      self.assertEqual(tr_rttm.hyp_spk_llm, "1 1 1 1 1 2 2 2 2")

      with mock.patch.object(llm, "DiarizationLMRefiner", return_value=refiner):
        cli.main([
            "refine",
            "--whisperx-json",
            wx_p,
            "--output-json",
            out_wx_p,
            "--split-segments",
        ])
        cli.main([
            "refine",
            "--rttm",
            rttm_p,
            "--transcript-json",
            wx_p,
            "--output-rttm",
            out_rttm_p,
            "--output-srt",
            out_srt_p,
        ])
      self.assertTrue(os.path.isfile(out_wx_p))
      self.assertTrue(os.path.isfile(out_rttm_p))
      self.assertTrue(os.path.isfile(out_srt_p))

    # 4. turns_to_pyannote_annotation & to_pyannote_annotation with mock
    fake_pyannote = mock.MagicMock()

    class _MockAnn(dict):

      def __init__(self, uri=""):
        super().__init__()
        self.uri = uri

    fake_pyannote.Annotation = _MockAnn
    fake_pyannote.Segment = lambda s, e: (s, e)
    with mock.patch.dict("sys.modules", {"pyannote.core": fake_pyannote}):
      ann_out = tr_py.to_pyannote_annotation()
      self.assertEqual(ann_out.uri, "call_99")
      self.assertGreaterEqual(len(ann_out), 2)

  def test_llm_gpu_offload_and_bnb_quantization(self) -> None:
    from unittest import mock
    import diarizers

    # 1. Invalid quantization raises ValueError
    with self.assertRaises(ValueError):
      llm.DiarizationLMRefiner(quantization="2bit")

    # 2. GGUF auto GPU layer offload on CUDA/MPS vs 0 on CPU
    r_cpu = llm.DiarizationLMRefiner(device="cpu")
    self.assertEqual(r_cpu._resolve_gguf_gpu_layers(), 0)
    r_cuda = llm.DiarizationLMRefiner(device="cuda:0")
    self.assertEqual(r_cuda._resolve_gguf_gpu_layers(), -1)
    r_mps = llm.DiarizationLMRefiner(device="mps")
    self.assertEqual(r_mps._resolve_gguf_gpu_layers(), -1)
    r_custom = llm.DiarizationLMRefiner(device="cuda:0", n_gpu_layers=24)
    self.assertEqual(r_custom._resolve_gguf_gpu_layers(), 24)

    fake_llama_mod = mock.MagicMock()
    captured = {}

    def _cap_llama(**kwargs):
      captured.update(kwargs)
      return mock.MagicMock()

    fake_llama_mod.Llama = _cap_llama
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf_file:
      r_gguf_gpu = llm.DiarizationLMRefiner(
          model_path_or_repo=tf_file.name,
          backend="gguf",
          device="cuda:0",
      )
      with mock.patch.dict("sys.modules", {"llama_cpp": fake_llama_mod}):
        r_gguf_gpu._ensure_loaded()
      self.assertEqual(captured.get("n_gpu_layers"), -1)

    # 3. HF 4-bit / 8-bit BitsAndBytesConfig wiring & skip .to(device)
    fake_tf = mock.MagicMock()
    fake_model = mock.MagicMock()
    fake_tf.AutoModelForCausalLM.from_pretrained.return_value = fake_model
    r_4bit = llm.DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        backend="transformers",
        device="cuda:0",
        quantization="4bit",
    )
    with (
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch.dict("sys.modules", {"transformers": fake_tf}),
    ):
      r_4bit._ensure_loaded()
    self.assertTrue(fake_tf.BitsAndBytesConfig.called)
    load_kw = fake_tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    self.assertIn("quantization_config", load_kw)
    self.assertEqual(load_kw["device_map"], {"": "cuda:0"})
    self.assertFalse(fake_model.to.called)

    # Missing bitsandbytes raises helpful ImportError
    r_8bit = llm.DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        backend="transformers",
        device="cuda:0",
        quantization="8bit",
    )
    with (
        mock.patch("importlib.util.find_spec", return_value=None),
        mock.patch.dict("sys.modules", {"transformers": fake_tf}),
    ):
      with self.assertRaises(ImportError):
        r_8bit._ensure_loaded()

    # Pipeline forwards llm_quantization and llm_n_gpu_layers
    p_q = diarizers.DiarizersPipeline.from_pretrained(
        profile="fast",
        device="cuda:0",
        llm_quantization="4bit",
        llm_n_gpu_layers=-1,
    )
    assert p_q.llm_refiner is not None
    self.assertEqual(p_q.llm_refiner.quantization, "4bit")
    self.assertEqual(p_q.llm_refiner.n_gpu_layers, -1)

  def test_v140_remediation_edge_cases(self) -> None:
    import unicodedata
    from unittest import mock
    from diarizers import adapters
    from diarizers import forced_alignment as fa

    # 1. Dual-track tokenizer: no ASCII punct tokens, Thai marks, CJK spacing,
    # and v1.3.0 em-dash parity in normalize_text().
    for p_ch in alignment.PUNCTUATIONS:
      self.assertEqual(alignment._normalize_single_token(p_ch), "")
    self.assertEqual(
        alignment.tokenize_with_display("Hello , world ! Wait ..."),
        [("hello", "Hello,"), ("world", "world!"), ("wait", "Wait...")],
    )
    self.assertEqual(
        alignment.normalize_text("hello—world and foo/bar"),
        "hello—world and foo/bar",
    )
    thai_pairs = alignment.tokenize_with_display("สวัสดีครับ วันนี้อากาศดีมาก")
    lone_marks = [
        nw for nw, _ in thai_pairs
        if len(nw) == 1 and unicodedata.category(nw).startswith("M")
    ]
    self.assertEqual(lone_marks, [])
    self.assertEqual(
        types.join_display_words(["今天", "学习", "Python", "。", "明天", "继续"]),
        "今天学习 Python。明天继续",
    )
    self.assertEqual(
        types.join_display_words(["Hello", "，", "世界", "！"]),
        "Hello，世界！",
    )
    self.assertEqual(types.join_display_words(["(", "Hello", ")"]), "(Hello)")

    # 2. load_audio_16k empty 2D stereo & 3D arrays without warnings
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      e1 = diarization.load_audio_16k(np.zeros((0, 2), dtype=np.float32))
      e2 = diarization.load_audio_16k(np.zeros((2, 0), dtype=np.float32))
      a3 = diarization.load_audio_16k(np.ones((1, 2, 100), dtype=np.float32))
    self.assertEqual(e1.shape, (0,))
    self.assertEqual(e2.shape, (0,))
    self.assertEqual(a3.shape, (100,))
    self.assertEqual(
        [w for w in caught if issubclass(w.category, RuntimeWarning)], []
    )

    # 3. WhisperX None timestamps, multi-word word_segments, CJK parity,
    # generators, explicit use_locality_gate override, & word_segments retention
    wx_real = {
        "language": "en",
        "segments": [{
            "start": 0.0,
            "end": 3.0,
            "speaker": "SPEAKER_00",
            "text": "Welcome to 100% New York today.",
            "words": [
                {"word": "Welcome", "start": 0.0, "end": 0.5,
                 "speaker": "SPEAKER_00"},
                {"word": "to", "start": 0.5, "end": 0.8,
                 "speaker": "SPEAKER_00"},
                {"word": "100%", "start": None, "end": None,
                 "speaker": "SPEAKER_00"},
                {"word": "New York", "start": 1.2, "end": 2.0,
                 "speaker": "SPEAKER_00"},
                {"word": "today.", "start": 2.0, "end": 2.8,
                 "speaker": "SPEAKER_01"},
            ],
        }],
        "word_segments": [
            {"word": "Welcome", "start": 0.0, "end": 0.5,
             "speaker": "SPEAKER_00"},
            {"word": "to", "start": 0.5, "end": 0.8,
             "speaker": "SPEAKER_00"},
            {"word": "100%", "start": None, "end": None,
             "speaker": "SPEAKER_00"},
            {"word": "New York", "start": 1.2, "end": 2.0,
             "speaker": "SPEAKER_00"},
            {"word": "today.", "start": 2.0, "end": 2.8,
             "speaker": "SPEAKER_01"},
        ],
    }
    llm_calls = [0]

    def _id_comp(prompt: str) -> str:
      llm_calls[0] += 1
      return prompt.replace(" --> ", "") + " [eod]"

    id_ref = llm.DiarizationLMRefiner(completion_fn=_id_comp)
    tr_wx_py = adapters.refine_pyannote(
        [(0.0, 2.0, "SPEAKER_00"), (2.0, 3.0, "SPEAKER_01")],
        wx_real,
        refiner=id_ref,
    )
    self.assertEqual(len(tr_wx_py.words), 6)
    self.assertEqual(llm_calls[0], 1)

    wx_split_none = adapters.refine_whisperx(
        {
            "segments": [{
                "start": 0.0,
                "end": 2.0,
                "speaker": "SPEAKER_00",
                "text": "Hello 100%",
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.5,
                     "speaker": "SPEAKER_00"},
                    {"word": "100%", "start": None, "end": None,
                     "speaker": "SPEAKER_01"},
                ],
            }]
        },
        refiner=id_ref,
        split_segments_on_speaker_change=True,
    )
    self.assertEqual(len(wx_split_none["segments"]), 2)

    # Generator input to refine_rttm
    rttm_s = "SPEAKER g1 1 0.000 2.000 <NA> <NA> spk1 <NA> <NA>\n"
    gen_w = (types.WordSegment(w, i * 0.4, (i + 1) * 0.4)
             for i, w in enumerate(["hello", "world"]))
    tr_gen = adapters.refine_rttm(rttm_s, gen_w, refiner=id_ref)
    self.assertEqual(len(tr_gen.words), 2)

    # Explicit use_locality_gate=False override with pre-initialized refiner
    w_3spk = [
        {
            "word": f"w{i}",
            "start": i * 0.3,
            "end": (i + 1) * 0.3,
            "speaker": (
                "SPEAKER_00" if i < 10
                else ("SPEAKER_01" if i < 20 else "SPEAKER_02")
            ),
        }
        for i in range(24)
    ]
    wx_3spk = {
        "segments": [{
            "start": 0.0,
            "end": 7.2,
            "speaker": "SPEAKER_00",
            "text": " ".join(w["word"] for w in w_3spk),
            "words": w_3spk,
        }]
    }

    def _flip_s2(_p: str) -> str:
      toks = (
          ["<speaker:1>"] + [f"w{i}" for i in range(20)]
          + ["<speaker:3>"] + [f"w{i}" for i in range(20, 24)]
      )
      return " ".join(toks) + " [eod]"

    ref_lg_on = llm.DiarizationLMRefiner(
        prompt_config=configs.PromptConfig(use_locality_gate=True),
        completion_fn=_flip_s2,
    )
    out_raw = adapters.refine_whisperx(
        wx_3spk, refiner=ref_lg_on, use_locality_gate=False
    )
    self.assertFalse(out_raw["diarizers_meta"]["use_locality_gate"])
    self.assertEqual(out_raw["diarizers_meta"]["relabeled_words"], 10)
    self.assertTrue(ref_lg_on.prompt_config.use_locality_gate)
    tr_raw = adapters.refine_pyannote(
        [(0.0, 3.0, "A"), (3.0, 6.0, "B"), (6.0, 7.2, "C")],
        wx_3spk,
        refiner=ref_lg_on,
        use_locality_gate=False,
    )
    self.assertTrue(all(w.speaker == "1" for w in tr_raw.words[10:20]))

    # Mixed segments do not truncate word_segments
    wx_mixed = {
        "segments": [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00",
             "text": "Hello there"},
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01", "text": "Hi",
             "words": [{"word": "Hi", "start": 1.0, "end": 1.5,
                        "speaker": "SPEAKER_01"}]},
        ],
        "word_segments": [
            {"word": "Hello", "start": 0.0, "end": 0.4,
             "speaker": "SPEAKER_00"},
            {"word": "there", "start": 0.4, "end": 1.0,
             "speaker": "SPEAKER_00"},
            {"word": "Hi", "start": 1.0, "end": 1.5, "speaker": "SPEAKER_01"},
        ],
    }
    out_mixed = adapters.refine_whisperx(wx_mixed, refiner=id_ref)
    self.assertEqual(len(out_mixed["word_segments"]), 3)

    # Pyannote speaker label formatting avoids SPEAKER_-1 / SPEAKER_speaker_1
    self.assertEqual(
        types.format_pyannote_speaker_label("0", zero_based=True), "SPEAKER_00"
    )
    self.assertEqual(
        types.format_pyannote_speaker_label("speaker_1", zero_based=False),
        "SPEAKER_00",
    )

    # 4. Pipeline does not leak stale last_detected_language with precomputed
    class _LangASR:
      accepts_waveform_array = True
      last_detected_language = "zh"

      def __call__(self, audio_in):
        del audio_in
        self.last_detected_language = "zh"
        return [types.WordSegment("你", 0.0, 0.5)]

    seen_langs = []

    class _SpyAl(fa.Qwen3ForcedAligner):

      def __call__(self, audio_input, words, language=None):
        del audio_input
        seen_langs.append(language)
        self.last_alignment_applied = True
        return list(words)

    pipe_nl = pipeline.DiarizersPipeline(
        asr_backend=_LangASR(),
        word_aligner=_SpyAl(language=None),
        diarizer_backend=lambda a, num_speakers=None: [
            types.SpeakerTurn(0.0, 1.0, "1")
        ],
    )
    tr_1 = pipe_nl(np.zeros(16000, dtype=np.float32))
    self.assertEqual(tr_1.language, "zh")
    tr_2 = pipe_nl(
        np.zeros(16000, dtype=np.float32),
        precomputed_words=[types.WordSegment("hello", 0.0, 0.5)],
    )
    self.assertIsNone(tr_2.language)
    self.assertIsNone(seen_langs[-1])

    # 5. WhisperWordASR skips silent intro chunk for language detection
    sil_chunk = np.zeros(30 * 16000, dtype=np.float32)
    sig_chunk = 0.1 * np.sin(
        2 * np.pi * 440.0 * np.linspace(0, 5.0, 5 * 16000, dtype=np.float32)
    )
    probes, _ = asr._select_language_probe_chunks([sil_chunk, sig_chunk])
    self.assertEqual(probes, [1])

    # 6. DiarizationLMRefiner backend="auto" on CUDA offloads GGUF & respects
    # quantization="4bit" on CPU
    fake_llama_mod = mock.MagicMock()
    cap_cuda = {}

    def _cap_cuda_llama(**kw):
      cap_cuda.update(kw)
      return mock.MagicMock()

    fake_llama_mod.Llama = _cap_cuda_llama
    fake_hf_hub = mock.MagicMock()
    fake_hf_hub.hf_hub_download.return_value = "/tmp/fake-12b.gguf"
    r_auto_cuda = llm.DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        backend="auto",
        device="cuda:0",
    )
    with (
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch.dict(
            "sys.modules",
            {"llama_cpp": fake_llama_mod, "huggingface_hub": fake_hf_hub},
        ),
    ):
      r_auto_cuda._ensure_loaded()
    self.assertEqual(cap_cuda.get("n_gpu_layers"), -1)

    r_auto_q4 = llm.DiarizationLMRefiner(
        model_path_or_repo="diarizers-community/DiarizationLM-Gemma-4-12B-v1",
        backend="auto",
        device="cpu",
        quantization="4bit",
    )
    fake_tf = mock.MagicMock()

    def _find_spec_no_bnb(name: str):
      if name == "llama_cpp":
        return object()
      return None

    with (
        mock.patch("importlib.util.find_spec", side_effect=_find_spec_no_bnb),
        mock.patch.dict(
            "sys.modules",
            {
                "llama_cpp": fake_llama_mod,
                "huggingface_hub": fake_hf_hub,
                "transformers": fake_tf,
            },
        ),
    ):
      with self.assertRaises(ImportError):
        r_auto_q4._ensure_loaded()

  def test_v140_round3_edge_cases(self) -> None:
    import importlib.util
    import pathlib
    import sys
    import types as py_types
    from diarizers import adapters

    # 1. Unassigned acoustic columns never collide in confidence or RTTM
    probs_k3 = np.array(
        [
            [0.30, 0.65, 0.05],
            [0.30, 0.65, 0.05],
            [0.35, 0.05, 0.60],
            [0.35, 0.05, 0.60],
            [0.90, 0.05, 0.05],
            [0.90, 0.05, 0.05],
        ],
        dtype=np.float32,
    )
    w_k3 = [
        types.WordSegment("first", 0.0, 0.2, display_word="First"),
        types.WordSegment("second", 0.2, 0.4, display_word="second."),
    ]
    ac_spks, spk_to_col = alignment.assign_speakers_from_probs_with_map(
        w_k3, probs_k3, frame_dt=0.1, normalize_speaker_ids=True
    )
    self.assertEqual(ac_spks, ["1", "2"])
    self.assertEqual(spk_to_col, {"1": 1, "2": 2})
    confs = alignment.compute_word_speaker_confidence(
        w_k3, probs_k3, frame_dt=0.1, speaker_to_col=spk_to_col
    )
    self.assertEqual(confs[0]["second_best_speaker"], "3")
    self.assertEqual(confs[1]["second_best_speaker"], "3")
    self.assertNotEqual(confs[0]["second_best_speaker"], ac_spks[0])
    tr_k3 = types.DiarizedTranscript(
        utterance_id="k3",
        words=[
            types.DiarizedWord("first", 0.0, 0.2, "1", "1"),
            types.DiarizedWord("second", 0.2, 0.4, "2", "2"),
        ],
        duration_sec=0.6,
        frame_probs=probs_k3,
        frame_dt=0.1,
        speaker_to_col=spk_to_col,
    )
    rttm_k3 = tr_k3.to_rttm()
    self.assertIn("0.400 0.200 <NA> <NA> speaker_3", rttm_k3)

    # 2. CJK spaced punct & unspaced to_text() in extract_text_and_spk + LLM
    cjk_calls = []

    def _cjk_comp(prompt: str) -> str:
      cjk_calls.append(prompt)
      return "<speaker:1> 你 好 <speaker:2> 谢 谢"

    ref_cjk = llm.DiarizationLMRefiner(completion_fn=_cjk_comp)
    rt_t, rt_s = ref_cjk.refine_transcript(
        "<speaker:1> 你 好 。 <speaker:2> 谢 谢 ！"
    )
    self.assertEqual(len(cjk_calls), 1)
    self.assertEqual(rt_t, "你 好 谢 谢")
    self.assertEqual(rt_s, "1 1 2 2")
    cjk_t, cjk_s = alignment.extract_text_and_spk(
        "<speaker:1> 你好，世界！ <speaker:2> 明天见。"
    )
    self.assertEqual(cjk_t, "你 好 世 界 明 天 见")
    self.assertEqual(cjk_s, "1 1 1 1 2 2 2")

    # 3. refine_whisperx preserves integer speaker=0 (even after speaker=1)
    # and CLI `refine --whisperx-json` writes RTTM, SRT, and VTT outputs.
    wx_prompts = []

    def _cap_wx(p: str) -> str:
      wx_prompts.append(p)
      return p.split("-->")[0]

    ref_wx = llm.DiarizationLMRefiner(completion_fn=_cap_wx)
    wx_zero = {
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker": 1,
                "text": "Hello Laura",
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.5, "speaker": 1},
                    {"word": "Laura", "start": 0.5, "end": 1.0, "speaker": 1},
                ],
            },
            {
                "start": 1.0,
                "end": 2.0,
                "speaker": 0,
                "text": "Hi Tom!",
                "words": [
                    {"word": "Hi", "start": 1.0, "end": 1.5, "speaker": 0},
                    {"word": "Tom!", "start": 1.5, "end": 2.0, "speaker": 0},
                ],
            },
        ]
    }
    res_wx = adapters.refine_whisperx(wx_zero, refiner=ref_wx)
    self.assertIn("<speaker:2>", wx_prompts[0])
    self.assertEqual([s["speaker"] for s in res_wx["segments"]], ["1", "0"])
    self.assertEqual(
        [w["speaker"] for s in res_wx["segments"] for w in s["words"]],
        ["1", "1", "0", "0"],
    )
    with tempfile.TemporaryDirectory() as td:
      wx_p = os.path.join(td, "wx.json")
      o_j = os.path.join(td, "out.json")
      o_r = os.path.join(td, "out.rttm")
      o_s = os.path.join(td, "out.srt")
      o_v = os.path.join(td, "out.vtt")
      with open(wx_p, "w", encoding="utf-8") as f:
        json.dump(wx_zero, f)
      cli.main([
          "refine",
          "--whisperx-json",
          wx_p,
          "--llm-model",
          "none",
          "--no-punctuation",
          "--output-json",
          o_j,
          "--output-rttm",
          o_r,
          "--output-srt",
          o_s,
          "--output-vtt",
          o_v,
      ])
      self.assertTrue(os.path.isfile(o_j))
      self.assertTrue(os.path.isfile(o_r))
      self.assertTrue(os.path.isfile(o_s))
      self.assertTrue(os.path.isfile(o_v))
      with open(o_s, "r", encoding="utf-8") as f:
        srt_c = f.read()
      self.assertNotIn("!", srt_c)

    # 4. Opening punct, em-dash spacing, and Spanish inverted punct
    sp_pairs = alignment.tokenize_with_display(
        "¿Cómo estás? ¡Muy bien, gracias!"
    )
    self.assertEqual(
        [n for n, _ in sp_pairs], ["cómo", "estás", "muy", "bien", "gracias"]
    )
    self.assertEqual(
        types.join_display_words([d for _, d in sp_pairs]),
        "¿Cómo estás? ¡Muy bien, gracias!",
    )
    em_pairs = alignment.tokenize_with_display("Hello — world")
    self.assertEqual(
        types.join_display_words([d for _, d in em_pairs]), "Hello — world"
    )
    wd_open = asr.word_dicts_to_word_segments([
        {"word": "He", "start": 0.0, "end": 0.2},
        {"word": "said", "start": 0.2, "end": 0.4},
        {"word": "(", "start": 0.4, "end": 0.45},
        {"word": "quietly", "start": 0.45, "end": 0.8},
        {"word": ")", "start": 0.8, "end": 0.85},
    ])
    self.assertEqual(
        types.join_display_words([w.display_text for w in wd_open]),
        "He said (quietly)",
    )
    wd_lead = asr.word_dicts_to_word_segments([
        {"word": "(", "start": 0.0, "end": 0.05},
        {"word": "Hello", "start": 0.05, "end": 0.4},
        {"word": ")", "start": 0.4, "end": 0.45},
    ])
    self.assertEqual(
        types.join_display_words([w.display_text for w in wd_lead]), "(Hello)"
    )

    class _FWWord:

      def __init__(self, word: str, start: float, end: float):
        self.word = word
        self.start = start
        self.end = end
        self.probability = 0.9

    class _FWSeg:

      def __init__(self, words):
        self.words = words
        self.start = words[0].start
        self.end = words[-1].end

    class _FWModel:

      def transcribe(self, wav, **kwargs):
        del wav, kwargs
        ws = [
            _FWWord("He", 0.0, 0.2),
            _FWWord("said", 0.2, 0.4),
            _FWWord("(", 0.4, 0.45),
            _FWWord("hi", 0.45, 0.7),
            _FWWord(")", 0.7, 0.75),
            _FWWord("—", 0.75, 0.8),
            _FWWord("yes!", 0.8, 1.1),
        ]
        info = py_types.SimpleNamespace(
            language="en", language_probability=0.99
        )
        return [_FWSeg(ws)], info

    fw = asr.FasterWhisperWordASR()
    fw.model = _FWModel()
    fw_out = fw(np.ones(16000, dtype=np.float32) * 0.1)
    self.assertEqual(
        types.join_display_words([w.display_text for w in fw_out]),
        "He said (hi) — yes!",
    )

    # 5. DiarizationLMRefiner accepts pathlib.Path without AttributeError
    r_path = llm.DiarizationLMRefiner(
        model_path_or_repo=pathlib.Path("/tmp/nonexistent_diarizers_r3.gguf"),
        backend="auto",
        device="cpu",
    )
    self.assertIsInstance(r_path.model_path_or_repo, str)
    with self.assertRaises(Exception) as ctx:
      r_path._ensure_loaded()
    self.assertNotIsInstance(ctx.exception, AttributeError)

    # 6. hf_space/app.py caches one WhisperWordASR per model_name across langs
    app_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "hf_space",
        "app.py",
    )
    if os.path.isfile(app_path):
      had_gradio = "gradio" in sys.modules
      if not had_gradio:
        sys.modules["gradio"] = py_types.ModuleType("gradio")
      try:
        spec = importlib.util.spec_from_file_location("_hf_app_r3", app_path)
        assert spec is not None and spec.loader is not None
        hf_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hf_mod)
        hf_mod._ASR_CACHE.clear()
        a_auto = hf_mod._get_asr("openai/whisper-large-v3-turbo", language=None)
        a_en = hf_mod._get_asr("openai/whisper-large-v3-turbo", language="en")
        a_zh = hf_mod._get_asr("openai/whisper-large-v3-turbo", language="zh")
        self.assertEqual(len(hf_mod._ASR_CACHE), 1)
        self.assertIs(a_auto, a_en)
        self.assertIs(a_en, a_zh)
        self.assertEqual(a_zh.language, "zh")
      finally:
        if not had_gradio:
          sys.modules.pop("gradio", None)

  def test_v140_round3_final_five_defects(self) -> None:
    import types as py_types
    from unittest import mock
    import wave
    from diarizers import adapters
    from diarizers import forced_alignment as fa

    # DEFECT-R3-1: Adjacent CJK/punctuation speaker tags in extract_text_and_spk
    zh_adj = "<speaker:1>你好，请问你是谁？<speaker:2>我是张三。"
    zh_t, zh_s = alignment.extract_text_and_spk(zh_adj)
    self.assertEqual(zh_t, "你 好 请 问 你 是 谁 我 是 张 三")
    self.assertEqual(zh_s, "1 1 1 1 1 1 1 2 2 2 2")
    self.assertNotIn("<speaker:", zh_t)

    # refine_utterance & refine_transcript preserve speaker 2 with adjacent tags
    ref_adj = llm.DiarizationLMRefiner(completion_fn=lambda _p: zh_adj)
    rt_text, rt_spk = ref_adj.refine_transcript(zh_adj)
    self.assertNotIn("<speaker:", rt_text)
    self.assertEqual(rt_text, "你 好 请 问 你 是 谁 我 是 张 三")
    self.assertEqual(rt_spk, "1 1 1 1 1 1 1 2 2 2 2")

    raw_u, lg_u, _ = ref_adj.refine_utterance(
        hyp_text="你 好 请 问 你 是 谁 我 是 张 三",
        hyp_spk="1 1 1 1 1 1 1 1 1 1 1",
    )
    self.assertEqual(raw_u, "1 1 1 1 1 1 1 2 2 2 2")
    self.assertEqual(lg_u, "1 1 1 1 1 1 1 2 2 2 2")

    # Mixed CJK+English, adjacent Latin punct, and malformed/nested tags
    mix_t, mix_s = alignment.extract_text_and_spk(
        "<speaker:1>我在用Python。<speaker:2>Really?真不错！"
    )
    self.assertEqual(mix_t, "我 在 用 python really 真 不 错")
    self.assertEqual(mix_s, "1 1 1 1 2 2 2 2")

    lat_t, lat_s = alignment.extract_text_and_spk(
        "<speaker:1>Hello.<speaker:2>Hi!"
    )
    self.assertEqual(lat_t, "Hello. Hi!")
    self.assertEqual(lat_s, "1 2")

    mal_t, mal_s = alignment.extract_text_and_spk(
        "<speaker:1>你好<speaker:abc>世界<speaker:99>再见"
    )
    self.assertEqual(mal_t, "你 好 世 界 再 见")
    self.assertEqual(mal_s, "1 1 1 1 1 1")

    nest_t, nest_s = alignment.extract_text_and_spk(
        "<speaker:1> hi <speaker:2<speaker:3> world"
    )
    self.assertEqual(nest_t, "hi world")
    self.assertEqual(nest_s, "1 3")

    # DEFECT-R3-2: Whitespace in recording_id / speaker labels in NIST RTTM
    tr_ws = types.DiarizedTranscript(
        utterance_id="My Meeting Recording",
        words=[
            types.DiarizedWord("hello", 0.0, 0.5, "Speaker 1", "Speaker 1"),
            types.DiarizedWord("there", 0.6, 1.1, "Speaker 2", "Speaker 2"),
            types.DiarizedWord("ok", 1.2, 1.6, "Alice Smith", "Alice Smith"),
        ],
    )
    rttm_ws = tr_ws.to_rttm(mode="words")
    rttm_lines = [ln for ln in rttm_ws.splitlines() if ln.strip()]
    self.assertEqual(len(rttm_lines), 3)
    for ln in rttm_lines:
      self.assertEqual(len(ln.split()), 10)
    parsed_ws = evaluation.parse_rttm(rttm_ws)
    self.assertIn("My_Meeting_Recording", parsed_ws)
    parsed_spks = [s for _, _, s in parsed_ws["My_Meeting_Recording"]]
    self.assertEqual(len(set(parsed_spks)), 3)
    self.assertEqual(
        parsed_spks, ["Speaker_1", "Speaker_2", "speaker_Alice_Smith"]
    )

    # Blank rec_id / speaker fallbacks still produce valid 10-column RTTM
    tr_blank = types.DiarizedTranscript(
        utterance_id="   ",
        words=[types.DiarizedWord("hi", 0.0, 0.4, "  ", "  ")],
    )
    rttm_blank = tr_blank.to_rttm(recording_id="   ", mode="words")
    self.assertEqual(len(rttm_blank.split()), 10)
    self.assertIn("audio", evaluation.parse_rttm(rttm_blank))

    # CLI `refine --whisperx-json "My Meeting Recording.json"` RTTM round-trip
    with tempfile.TemporaryDirectory() as td:
      wx_space_p = os.path.join(td, "My Meeting Recording.json")
      out_rttm_p = os.path.join(td, "out.rttm")
      with open(wx_space_p, "w", encoding="utf-8") as f:
        json.dump(
            {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "speaker": "Speaker 1",
                        "text": "Hello there",
                        "words": [
                            {"word": "Hello", "start": 0.0, "end": 0.5,
                             "speaker": "Speaker 1"},
                            {"word": "there", "start": 0.5, "end": 1.0,
                             "speaker": "Speaker 1"},
                        ],
                    },
                    {
                        "start": 1.2,
                        "end": 2.0,
                        "speaker": "Speaker 2",
                        "text": "Hi back",
                        "words": [
                            {"word": "Hi", "start": 1.2, "end": 1.6,
                             "speaker": "Speaker 2"},
                            {"word": "back", "start": 1.6, "end": 2.0,
                             "speaker": "Speaker 2"},
                        ],
                    },
                ]
            },
            f,
        )
      cli.main([
          "refine",
          "--whisperx-json",
          wx_space_p,
          "--llm-model",
          "none",
          "--output-rttm",
          out_rttm_p,
      ])
      with open(out_rttm_p, "r", encoding="utf-8") as f:
        cli_rttm = f.read().strip()
      for ln in cli_rttm.splitlines():
        self.assertEqual(len(ln.split()), 10)
      parsed_cli = evaluation.parse_rttm(cli_rttm)
      self.assertIn("My_Meeting_Recording", parsed_cli)
      self.assertEqual(
          [s for _, _, s in parsed_cli["My_Meeting_Recording"]],
          ["Speaker_1", "Speaker_2"],
      )

    # DEFECT-R3-3: Empty speakers, "word": None, and FasterWhisper None ts
    wx_empty_spk = {
        "segments": [
            {"start": 0.0, "end": 1.0, "speaker": "", "text": "Hello world"},
            {"start": 1.0, "end": 2.0, "speaker": "   ", "text": "Good day"},
            {"start": 2.0, "end": 2.5, "speaker": "", "text": None},
        ]
    }
    tr_emp = adapters.whisperx_to_diarized_transcript(wx_empty_spk)
    self.assertEqual(
        len(tr_emp.hyp_text.split()), len(tr_emp.hyp_spk.split())
    )
    self.assertNotIn("none", tr_emp.hyp_text.split())
    ev_emp = evaluation.evaluate_utterance(
        tr_emp.hyp_text, tr_emp.hyp_text, tr_emp.hyp_spk, tr_emp.hyp_spk
    )
    self.assertAlmostEqual(ev_emp["WDER"], 0.0)

    tw_none = asr.turns_to_word_segments([
        {"text": "Hello world", "speaker": "", "start": 0.0, "end": 1.0},
        {"transcript": None, "text": None, "speaker": "   "},
    ])
    self.assertEqual([w.word for w in tw_none], ["hello", "world"])
    self.assertTrue(all(w.speaker is None for w in tw_none))

    wd_none = asr.word_dicts_to_word_segments([
        {"word": "Hello", "start": 0.0, "end": 0.4, "speaker": ""},
        {"word": None, "start": 0.4, "end": 0.6, "speaker": "SPEAKER_00"},
        {"word": "world", "start": 0.6, "end": 1.0, "speaker": "SPEAKER_01"},
    ])
    self.assertEqual([w.word for w in wd_none], ["hello", "world"])
    self.assertIsNone(wd_none[0].speaker)

    seen_wx_prompts = []

    def _cap_none_wx(p: str) -> str:
      seen_wx_prompts.append(p)
      return p.split("-->")[0]

    wx_with_none = {
        "segments": [{
            "start": 0.0,
            "end": 1.5,
            "speaker": "SPEAKER_00",
            "text": "Hello world",
            "words": [
                {"word": "Hello", "start": 0.0, "end": 0.5,
                 "speaker": "SPEAKER_00"},
                {"word": None, "start": 0.5, "end": 0.7,
                 "speaker": "SPEAKER_00"},
                {"word": "world", "start": 0.7, "end": 1.2,
                 "speaker": "SPEAKER_01"},
            ],
        }],
        "word_segments": [
            {"word": "Hello", "start": 0.0, "end": 0.5,
             "speaker": "SPEAKER_00"},
            {"word": None, "start": 0.5, "end": 0.7,
             "speaker": "SPEAKER_00"},
            {"word": "world", "start": 0.7, "end": 1.2,
             "speaker": "SPEAKER_01"},
        ],
    }
    tr_wx_none = adapters.whisperx_to_diarized_transcript(wx_with_none)
    self.assertEqual([w.word for w in tr_wx_none.words], ["hello", "world"])
    ref_wx_none = llm.DiarizationLMRefiner(completion_fn=_cap_none_wx)
    out_wx_none = adapters.refine_whisperx(
        wx_with_none,
        refiner=ref_wx_none,
        split_segments_on_speaker_change=True,
    )
    self.assertNotIn("none", seen_wx_prompts[0].lower())
    for seg in out_wx_none["segments"]:
      self.assertNotIn("None", seg["text"])

    class _FWNoneModel:

      def transcribe(self, wav, **kwargs):
        del wav, kwargs
        w_list = [
            py_types.SimpleNamespace(
                word="Hello", start=0.0, end=0.4, probability=0.9
            ),
            py_types.SimpleNamespace(
                word=None, start=None, end=None, probability=None
            ),
            py_types.SimpleNamespace(
                word="100%", start=None, end=None, probability=None
            ),
            py_types.SimpleNamespace(
                word="world", start=1.0, end=1.4, probability=0.8
            ),
        ]
        s1 = py_types.SimpleNamespace(words=w_list, start=0.0, end=1.4, text="")
        s2 = py_types.SimpleNamespace(
            words=None, start=None, end=None, text="Fallback text"
        )
        s3 = py_types.SimpleNamespace(
            words=None, start=None, end=None, text=None
        )
        info = py_types.SimpleNamespace(
            language="en", language_probability=0.98
        )
        return [s1, s2, s3], info

    fw_none = asr.FasterWhisperWordASR()
    fw_none.model = _FWNoneModel()
    fw_res = fw_none(np.ones(16000, dtype=np.float32) * 0.1)
    self.assertEqual(
        [w.word for w in fw_res],
        ["hello", "100%", "world", "fallback", "text"],
    )
    self.assertGreaterEqual(fw_res[1].start, 0.4)
    self.assertLessEqual(fw_res[1].end, 1.0)

    # DEFECT-R3-4: plan_alignment_chunks & aligner slicing near/past EOF
    eof_words = [
        types.WordSegment("tail", 5.0, 5.0),
        types.WordSegment("drift", 5.2, 5.5),
    ]
    eof_chunks = fa.plan_alignment_chunks(
        eof_words, duration_sec=5.0, pad_sec=0.0
    )
    self.assertEqual(len(eof_chunks), 1)
    self.assertGreaterEqual(eof_chunks[0]["audio_start_sec"], 0.0)
    self.assertLess(eof_chunks[0]["audio_start_sec"],
                    eof_chunks[0]["audio_end_sec"])
    self.assertLessEqual(eof_chunks[0]["audio_end_sec"], 5.0)
    self.assertEqual(fa.plan_alignment_chunks(eof_words, duration_sec=0.0), [])

    s_i, e_i, eff_s, eff_e = fa._slice_chunk_bounds(80000, 5.0, 5.0)
    self.assertEqual(e_i - s_i, 1600)
    self.assertAlmostEqual(eff_s, 4.9, places=4)
    self.assertAlmostEqual(eff_e, 5.0, places=4)

    wav_5s = np.ones(5 * 16000, dtype=np.float32) * 0.05
    wrote_frames = []

    def _inspect_audiocpp(cmd, **kwargs):
      del kwargs
      req_p = cmd[cmd.index("--request-sequence") + 1]
      with open(req_p, "r", encoding="utf-8") as rf:
        reqs = json.load(rf)
      for r in reqs:
        with wave.open(r["audio"], "rb") as wf:
          wrote_frames.append(wf.getnframes())
      proc = mock.MagicMock()
      proc.returncode = 0
      proc.stdout = (
          "request_index=0\n"
          'word_timestamps=[{"word":"tail","start_sample":1600,'
          '"end_sample":4800},{"word":"drift","start_sample":4800,'
          '"end_sample":7200}]\n'
      )
      proc.stderr = ""
      return proc

    al_eof = fa.AudioCppForcedAligner(
        gguf_path="/tmp/fake.gguf", audiocpp_cli_path="/tmp/fake_cli",
        pad_sec=0.0,
    )
    with (
        mock.patch.object(
            al_eof, "_find_audiocpp_cli", return_value="/tmp/fake_cli"
        ),
        mock.patch.object(
            al_eof, "_resolve_gguf_path", return_value="/tmp/fake.gguf"
        ),
        mock.patch("subprocess.run", side_effect=_inspect_audiocpp),
    ):
      res_eof = al_eof((wav_5s, 16000), eof_words)
    self.assertTrue(wrote_frames and all(n >= 1600 for n in wrote_frames))
    self.assertEqual([w.word for w in res_eof], ["tail", "drift"])
    self.assertTrue(all(0.0 <= w.start < w.end <= 5.05 for w in res_eof))

    # DEFECT-R3-5: Inline quote parity, katakana middle dot, join_display_words
    q_inline = alignment.tokenize_with_display('He said "Hello " to me')
    self.assertEqual(
        types.join_display_words([d for _, d in q_inline]),
        'He said "Hello" to me',
    )
    q_both = alignment.tokenize_with_display('He said " Hello " to me')
    self.assertEqual(
        types.join_display_words([d for _, d in q_both]),
        'He said "Hello" to me',
    )
    q_poss = alignment.tokenize_with_display("The dogs' bowls and 'yes ' ok")
    self.assertEqual(
        types.join_display_words([d for _, d in q_poss]),
        "The dogs' bowls and 'yes' ok",
    )
    wd_q = asr.word_dicts_to_word_segments([
        {"word": "He", "start": 0.0, "end": 0.2},
        {"word": "said", "start": 0.2, "end": 0.4},
        {"word": '"Hello', "start": 0.4, "end": 0.7},
        {"word": '"', "start": 0.7, "end": 0.75},
        {"word": "to", "start": 0.75, "end": 0.9},
        {"word": "me", "start": 0.9, "end": 1.1},
    ])
    self.assertEqual(
        types.join_display_words([w.display_text for w in wd_q]),
        'He said "Hello" to me',
    )

    # Japanese katakana middle dot U+30FB & double hyphen U+30A0 vs Lm chars
    ja_mid = alignment.tokenize_with_display("マイケル・ジャクソンです。")
    self.assertEqual(
        [n for n, _ in ja_mid],
        ["マ", "イ", "ケ", "ル", "ジ", "ャ", "ク", "ソ", "ン", "で", "す"],
    )
    self.assertEqual(len(ja_mid), 11)
    self.assertEqual(
        types.join_display_words([d for _, d in ja_mid]),
        "マイケル・ジャクソンです。",
    )
    ja_lm = alignment.tokenize_with_display("人々コーヒ゠です。")
    self.assertIn("々", [n for n, _ in ja_lm])
    self.assertIn("ー", [n for n, _ in ja_lm])
    self.assertNotIn("゠", [n for n, _ in ja_lm])
    self.assertEqual(
        types.join_display_words([d for _, d in ja_lm]),
        "人々コーヒ゠です。",
    )

    # join_display_words standalone inverted Spanish punct & ASCII double quotes
    self.assertEqual(
        types.join_display_words(["¿", "Cómo", "estás", "?", "¡", "Hola", "!"]),
        "¿Cómo estás? ¡Hola!",
    )
    self.assertEqual(
        types.join_display_words(["He", "said", '"', "Hello", '"', "to", "me"]),
        'He said "Hello" to me',
    )
    self.assertEqual(
        types.join_display_words(["He", "said", '"Hello', '"', "to", "me"]),
        'He said "Hello" to me',
    )
    self.assertEqual(
        types.join_display_words(["(", '"', "Hello", '"', ")"]),
        '("Hello")',
    )

    # extract_text_and_spk does not inflate word count on standalone em-dash
    em_text, em_spk = alignment.extract_text_and_spk(
        "<speaker:1> Hello, Laura! How are you? "
        "<speaker:2> Hi, Tom — great, thanks!"
    )
    self.assertEqual(len(em_text.split()), 9)
    self.assertEqual(em_spk, "1 1 1 1 1 2 2 2 2")

  def test_v140_round3_remediation_regressions(self) -> None:
    import types as py_types
    from diarizers import adapters

    # 1. whisperx_to_diarized_transcript with spaced speakers keeps word-level
    # labels while normalizing hyp_spk* and diarized_* to 1-indexed IDs.
    wx_spaced = {
        "language": "en",
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker": "Speaker 1",
                "text": "Hello world.",
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.4,
                     "speaker": "Speaker 1"},
                    {"word": "world.", "start": 0.5, "end": 1.0,
                     "speaker": "Speaker 1"},
                ],
            },
            {
                "start": 1.2,
                "end": 2.2,
                "speaker": "Speaker 2",
                "text": "Hi there.",
                "words": [
                    {"word": "Hi", "start": 1.2, "end": 1.6,
                     "speaker": "Speaker 2"},
                    {"word": "there.", "start": 1.7, "end": 2.2,
                     "speaker": "Speaker 2"},
                ],
            },
        ],
    }
    tr_sp = adapters.whisperx_to_diarized_transcript(
        wx_spaced, utterance_id="My Meeting"
    )
    self.assertEqual(tr_sp.hyp_text, "hello world hi there")
    self.assertEqual(tr_sp.hyp_spk, "1 1 2 2")
    self.assertEqual(tr_sp.hyp_spk_llm_raw, "1 1 2 2")
    self.assertEqual(tr_sp.hyp_spk_llm, "1 1 2 2")
    self.assertEqual(
        [w.speaker for w in tr_sp.words],
        ["Speaker 1", "Speaker 1", "Speaker 2", "Speaker 2"],
    )
    ev_sp = evaluation.evaluate_utterance(
        "hello world hi there", tr_sp.hyp_text, "1 1 2 2", tr_sp.hyp_spk_llm
    )
    self.assertAlmostEqual(ev_sp["WDER"], 0.0)
    ex_t, ex_s = alignment.extract_text_and_spk(tr_sp.diarized_after_llm)
    self.assertEqual(ex_t, "hello world hi there")
    self.assertEqual(ex_s, "1 1 2 2")

    # Shared mapping keeps acoustic_speaker vs refined speaker IDs consistent
    wx_diff = {
        "segments": [{
            "start": 0.0,
            "end": 1.0,
            "words": [
                {"word": "One", "start": 0.0, "end": 0.5,
                 "acoustic_speaker": "Speaker 1", "speaker": "Speaker 2"},
                {"word": "two", "start": 0.5, "end": 1.0,
                 "acoustic_speaker": "Speaker 2", "speaker": "Speaker 2"},
            ],
        }]
    }
    tr_diff = adapters.whisperx_to_diarized_transcript(wx_diff)
    self.assertEqual(tr_diff.hyp_spk, "1 2")
    self.assertEqual(tr_diff.hyp_spk_llm, "2 2")

    # Empty word speaker inside segmentless-speaker inherits previous word
    wx_inh = {
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker": "SPEAKER_00",
                "words": [
                    {"word": "Start", "start": 0.0, "end": 0.5,
                     "speaker": "SPEAKER_00"},
                ],
            },
            {
                "start": 1.0,
                "end": 2.0,
                "words": [
                    {"word": "Hello", "start": 1.0, "end": 1.4,
                     "speaker": "SPEAKER_01"},
                    {"word": "world", "start": 1.5, "end": 1.9, "speaker": ""},
                ],
            },
        ]
    }
    tr_inh = adapters.whisperx_to_diarized_transcript(wx_inh)
    self.assertEqual(
        [w.speaker for w in tr_inh.words],
        ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"],
    )

    # 2. Closing ASCII quotes paired with trailing punctuation + opening combos
    for raw_s, exp_s in [
        ('He said "Hello ", to me', 'He said "Hello", to me'),
        ('He said "Hello ". Next sentence.', 'He said "Hello". Next sentence.'),
        ('He said " Hello ", to me', 'He said "Hello", to me'),
        ('He said "Hello "! Really?', 'He said "Hello"! Really?'),
        ('He said ("Hello ") next', 'He said ("Hello") next'),
        ('He said (" Hello "), next', 'He said ("Hello"), next'),
        ('He said "(Hello )", ok?', 'He said "(Hello)", ok?'),
        ("He said ' Hello ', to me", "He said 'Hello', to me"),
        ("She said, 'Don't go '.", "She said, 'Don't go'."),
    ]:
      pairs = alignment.tokenize_with_display(raw_s)
      self.assertEqual(types.join_display_words([d for _, d in pairs]), exp_s)

    wd_qc = asr.word_dicts_to_word_segments([
        {"word": "He", "start": 0.0, "end": 0.2},
        {"word": "said", "start": 0.2, "end": 0.4},
        {"word": '"Hello', "start": 0.4, "end": 0.7},
        {"word": '",', "start": 0.7, "end": 0.8},
        {"word": "then", "start": 0.8, "end": 1.0},
        {"word": "left.", "start": 1.0, "end": 1.3},
    ])
    self.assertEqual(
        types.join_display_words([w.display_text for w in wd_qc]),
        'He said "Hello", then left.',
    )
    self.assertEqual(
        types.join_display_words(
            ["He", "said", '"Hello', '",', "then", "left."]
        ),
        'He said "Hello", then left.',
    )
    self.assertEqual(
        types.join_display_words(["He", "said", '("', "Hello", '"),', "ok"]),
        'He said ("Hello"), ok',
    )
    self.assertEqual(
        types.join_display_words(["He", "said", '"(Hello', ')"', "then", "ok"]),
        'He said "(Hello)" then ok',
    )

    # 3. FasterWhisperWordASR monotonic timestamps across None-bounded segs
    class _FWMonoModel:

      def transcribe(self, wav, **kwargs):
        del wav, kwargs
        seg1 = py_types.SimpleNamespace(
            start=0.0,
            end=2.0,
            text="Hello world",
            words=[
                py_types.SimpleNamespace(
                    word="Hello", start=0.0, end=0.8, probability=0.9
                ),
                py_types.SimpleNamespace(
                    word="world", start=0.9, end=2.0, probability=0.9
                ),
            ],
        )
        seg2 = py_types.SimpleNamespace(
            start=None,
            end=None,
            text="Second turn",
            words=[
                py_types.SimpleNamespace(
                    word="Second", start=None, end=None, probability=0.8
                ),
                py_types.SimpleNamespace(
                    word="turn", start=None, end=None, probability=0.8
                ),
            ],
        )
        seg3 = py_types.SimpleNamespace(
            start=None, end=None, text="Third turn", words=None
        )
        info = py_types.SimpleNamespace(
            language="en", language_probability=0.99
        )
        return [seg1, seg2, seg3], info

    fw_mono = asr.FasterWhisperWordASR()
    fw_mono.model = _FWMonoModel()
    mono_ws = fw_mono(np.zeros(16000 * 4, dtype=np.float32))
    self.assertEqual(len(mono_ws), 6)
    for prev_w, cur_w in zip(mono_ws[:-1], mono_ws[1:]):
      self.assertGreaterEqual(cur_w.start, prev_w.end - 1e-6)
    self.assertGreaterEqual(mono_ws[2].start, 2.0)

    # refine_json_dict skips None text/spk without fabricating literal 'none'
    seen_null_prompts = []
    ref_null = llm.DiarizationLMRefiner(
        completion_fn=lambda p: (seen_null_prompts.append(p) or p)
    )
    out_null = ref_null.refine_json_dict({
        "utterances": [
            {"utterance_id": "u_null", "hyp_text": None, "hyp_spk": None},
            {"utterance_id": "u_ref_null", "ref_text": None},
        ]
    })
    self.assertEqual(seen_null_prompts, [])
    self.assertEqual(out_null["utterances"][0]["hyp_spk_llm"], "")
    self.assertEqual(out_null["utterances"][1]["hyp_spk_llm"], "")

    # 4. Chinese shared punctuation round-trips without breaking English/mixed
    for raw_zh in [
        "迈克尔·杰克逊是谁？",
        "他说“你好”然后走了",
        "他说‘你好’然后走了",
        "你好——世界！",
        "你好……世界！",
        "你好——“世界”……再见！",
    ]:
      ps = alignment.tokenize_with_display(raw_zh)
      self.assertEqual(types.join_display_words([d for _, d in ps]), raw_zh)
    self.assertEqual(
        types.join_display_words(["他", "说", "“", "你", "好", "”", "然", "后"]),
        "他说“你好”然后",
    )
    self.assertEqual(
        types.join_display_words(["He", "said", "“Hello”", "then", "left"]),
        "He said “Hello” then left",
    )
    self.assertEqual(
        types.join_display_words(["Hello", "—", "world"]),
        "Hello — world",
    )
    self.assertEqual(
        types.join_display_words(["“你", "好”", "(world)!"]),
        "“你好” (world)!",
    )

    # 5. Residual defensive hardening checks:
    # - to_srt()/to_vtt() do not double-prefix "Speaker 1" labels
    srt_sp = tr_sp.to_srt()
    vtt_sp = tr_sp.to_vtt()
    self.assertIn("[Speaker 1]", srt_sp)
    self.assertNotIn("Speaker Speaker", srt_sp)
    self.assertIn("<v Speaker 1>", vtt_sp)
    self.assertNotIn("Speaker Speaker", vtt_sp)
    # - extract_text_and_spk handles space-padded tags and Speaker N tags
    sp_t, sp_s = alignment.extract_text_and_spk(
        "<speaker:1>hello <speaker: 2>world"
    )
    self.assertEqual(sp_t, "hello world")
    self.assertEqual(sp_s, "1 2")
    raw_txt_t, _ = alignment.extract_text_and_spk(tr_sp.to_text())
    self.assertNotIn("1>", raw_txt_t)
    self.assertNotIn("2>", raw_txt_t)
    # - _extract_turn_bounds & reconcile_chunk_speakers_hungarian tolerate None
    assigned_none = alignment.assign_speakers(
        [types.WordSegment("hi", 0.1, 0.4)],
        [{"start": None, "end": 1.0, "speaker": "2"}],
    )
    self.assertEqual(assigned_none, ["1"])
    raw_nc, lg_nc = alignment.reconcile_chunk_speakers_hungarian(
        ["hello", "world"], ["1", "2"], [None]
    )
    self.assertEqual(raw_nc, "1 2")
    self.assertEqual(lg_nc, "1 2")
    # - mixed unspaced Latin+quote/bracket+CJK and '90s apostrophe parity
    mix_q = alignment.tokenize_with_display('Hello"世界"')
    self.assertEqual(mix_q, [("hello", "Hello"), ("世", '"世'), ("界", '界"')])
    mix_q2 = alignment.tokenize_with_display('"Hello"世界')
    self.assertEqual(mix_q2, [("hello", '"Hello"'), ("世", "世"), ("界", "界")])
    mix_p = alignment.tokenize_with_display("Hello(世界)")
    self.assertEqual(mix_p, [("hello", "Hello"), ("世", "(世"), ("界", "界)")])
    dec_q = alignment.tokenize_with_display("in the '90s ' rock '")
    self.assertEqual(
        types.join_display_words([d for _, d in dec_q]),
        "in the '90s 'rock'",
    )


if __name__ == "__main__":
  unittest.main()
