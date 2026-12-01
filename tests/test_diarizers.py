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
        configs.DEFAULT_SEGMENTATION_MODEL, "pyannote/segmentation-3.0"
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
        "pyannote/segmentation-3.0",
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
      nn_enc = diarization.SpeechBrainECAPATDNN(in_mels=80, emb_dim=192)
      diar_nn = diarization.ECAPASpectralDiarizer(encoder=nn_enc)
      with mock.patch.object(
          diarization.PyanNetSegmentation,
          "from_pretrained",
          return_value="loaded_seg_net",
      ) as m_seg:
        loaded = diar_nn._ensure_segmentation_model()
        self.assertEqual(loaded, "loaded_seg_net")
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

    self.assertEqual(diarizers.__version__, "1.3.0")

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


if __name__ == "__main__":
  unittest.main()
