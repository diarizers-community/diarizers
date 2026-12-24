"""DiarizationLM post-processor supporting GGUF, Transformers, and LG-TPST."""

from collections.abc import Callable, Sequence
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

from diarizers import alignment
from diarizers import configs


def resolve_default_gguf_filename(model_path_or_repo: str) -> str:
  """Resolves the conventional Q4_K_M GGUF filename for a repo ID or path."""
  clean = str(model_path_or_repo).rstrip("/")
  base = os.path.basename(clean)
  if base.endswith(".gguf"):
    return base
  if base:
    return f"{base}-q4_k_m.gguf"
  return "DiarizationLM-Gemma-4-E4B-v2-q4_k_m.gguf"


def load_hf_diarizationlm_model(
    transformers_mod: Any,
    model_path_or_repo: str,
    dtype: Any,
    quantization_config: Any = None,
    device_map: Any = None,
) -> Any:
  """Loads Gemma 4 / Gemma 4 Unified (`12B-v1`) / CausalLM models safely."""
  load_kwargs: Dict[str, Any] = {}
  if quantization_config is not None:
    load_kwargs["quantization_config"] = quantization_config
    load_kwargs["device_map"] = (
        device_map if device_map is not None else "auto"
    )
  else:
    load_kwargs["torch_dtype"] = dtype
    if device_map is not None:
      load_kwargs["device_map"] = device_map

  try:
    return transformers_mod.AutoModelForCausalLM.from_pretrained(
        model_path_or_repo,
        **load_kwargs,
    )
  except ValueError:
    last_exc: Optional[Exception] = None
    for cls_name in (
        "Gemma4ForConditionalGeneration",
        "Gemma4UnifiedForConditionalGeneration",
        "AutoModelForImageTextToText",
    ):
      cls_cand = getattr(transformers_mod, cls_name, None)
      if cls_cand is None:
        continue
      try:
        return cls_cand.from_pretrained(
            model_path_or_repo,
            **load_kwargs,
        )
      except (ValueError, KeyError, TypeError) as exc:
        last_exc = exc
        continue
    if last_exc is not None:
      raise last_exc
    raise


def _normalize_quantization(quantization: Optional[str]) -> Optional[str]:
  """Validates and normalizes HF quantization mode ('4bit', '8bit', None)."""
  if quantization is None:
    return None
  q = str(quantization).strip().lower().replace("-", "").replace("_", "")
  if not q or q in ("none", "off", "false"):
    return None
  if q in ("4bit", "nf4", "int4", "bnb4bit"):
    return "4bit"
  if q in ("8bit", "int8", "bnb8bit"):
    return "8bit"
  raise ValueError(
      f"Unsupported quantization '{quantization}'. "
      "Choose '4bit', '8bit', or None."
  )


class DiarizationLMRefiner:
  """Post-processes diarized transcripts with DiarizationLM + LG-TPST."""

  def __init__(
      self,
      model_path_or_repo: Optional[Union[str, os.PathLike]] = None,
      gguf_filename: Optional[str] = None,
      backend: str = "auto",
      prompt_config: configs.PromptConfig = configs.DEFAULT_PROMPT_CONFIG,
      device: str = "cpu",
      n_ctx: int = 8192,
      n_threads: int = 8,
      flash_attn: bool = True,
      n_gpu_layers: Optional[int] = None,
      quantization: Optional[str] = None,
      completion_fn: Optional[Callable[[str], str]] = None,
      model_path: Optional[Union[str, os.PathLike]] = None,
  ):
    raw_model = model_path_or_repo or model_path
    self.model_path_or_repo: Optional[str] = (
        os.fspath(raw_model) if raw_model is not None else None
    )
    self.gguf_filename = gguf_filename
    self.backend = backend
    self.prompt_config = prompt_config
    self.device = device
    self.n_ctx = n_ctx
    self.n_threads = n_threads
    self.flash_attn = flash_attn
    self.n_gpu_layers = n_gpu_layers
    self.quantization = _normalize_quantization(quantization)
    self.completion_fn = completion_fn
    self._llm_instance: Any = None
    self._hf_tokenizer: Any = None
    self._hf_model: Any = None
    self._warned_passthrough: bool = False

  def _resolve_gguf_gpu_layers(self) -> int:
    """Resolves llama.cpp GPU layer offload count (-1 for CUDA/MPS)."""
    if self.n_gpu_layers is not None:
      return int(self.n_gpu_layers)
    dev_l = str(self.device or "cpu").strip().lower()
    if dev_l.startswith("cuda") or dev_l.startswith("mps"):
      return -1
    return 0

  def format_model_input(self, raw_prompt: str) -> str:
    """Formats chunk prompt with Gemma-4 turn template if enabled."""
    if self.prompt_config.use_gemma_turn_template:
      return f"<|turn>user\n{raw_prompt}<turn|>\n<|turn>model\n"
    return raw_prompt

  def _ensure_loaded(self) -> None:
    if (
        self.completion_fn is not None
        or self._llm_instance is not None
        or self._hf_model is not None
    ):
      return
    if not self.model_path_or_repo:
      return
    model_str = os.fspath(self.model_path_or_repo)

    explicit_gguf = (
        self.backend == "gguf"
        or (self.gguf_filename is not None)
        or model_str.endswith(".gguf")
    )
    auto_gguf = False
    if (
        not explicit_gguf
        and self.backend == "auto"
        and self.quantization is None
        and not os.path.isdir(model_str)
    ):
      import importlib.util

      auto_gguf = importlib.util.find_spec("llama_cpp") is not None

    use_gguf = explicit_gguf or auto_gguf
    gguf_path: Optional[str] = None
    if use_gguf:
      if os.path.isfile(model_str):
        gguf_path = model_str
      else:
        from huggingface_hub import hf_hub_download

        fname = self.gguf_filename or resolve_default_gguf_filename(model_str)
        try:
          gguf_path = hf_hub_download(repo_id=model_str, filename=fname)
        except Exception:
          if explicit_gguf:
            raise
          # Auto-mode repo without a GGUF artifact: fall back to transformers.
          use_gguf = False
          gguf_path = None

    if use_gguf and gguf_path is not None:
      from llama_cpp import Llama

      gpu_layers = self._resolve_gguf_gpu_layers()
      llama_kwargs: Dict[str, Any] = {
          "model_path": gguf_path,
          "n_ctx": self.n_ctx,
          "n_threads": self.n_threads,
          "flash_attn": self.flash_attn,
          "verbose": False,
      }
      if self.n_gpu_layers is not None or gpu_layers != 0:
        llama_kwargs["n_gpu_layers"] = gpu_layers
      try:
        self._llm_instance = Llama(**llama_kwargs)
      except TypeError:
        llama_kwargs.pop("flash_attn", None)
        try:
          self._llm_instance = Llama(**llama_kwargs)
        except TypeError:
          llama_kwargs.pop("n_gpu_layers", None)
          self._llm_instance = Llama(**llama_kwargs)
    else:
      import torch
      import transformers

      try:
        self._hf_tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_str
        )
      except AttributeError as exc:
        raise RuntimeError(
            f"Could not load tokenizer from '{model_str}' with "
            f"transformers {getattr(transformers, '__version__', '?')}. "
            "Gemma 4 models require transformers>=5.0.0 for the HF backend, "
            "or use backend='gguf' with llama-cpp-python."
        ) from exc

      quant_cfg = None
      device_map = None
      if self.quantization is not None:
        import importlib.util

        if importlib.util.find_spec("bitsandbytes") is None:
          raise ImportError(
              f"quantization='{self.quantization}' requires bitsandbytes. "
              'Install via `pip install "diarizers[gpu-quant]"` or use '
              "backend='gguf' with llama-cpp-python."
          )
        bnb_cls = getattr(transformers, "BitsAndBytesConfig", None)
        if bnb_cls is None:
          raise ImportError(
              "BitsAndBytesConfig is unavailable in this transformers version."
          )
        if self.quantization == "4bit":
          bf16_ok = (
              torch.cuda.is_available()
              and hasattr(torch.cuda, "is_bf16_supported")
              and torch.cuda.is_bf16_supported()
          )
          quant_cfg = bnb_cls(
              load_in_4bit=True,
              bnb_4bit_quant_type="nf4",
              bnb_4bit_compute_dtype=(
                  torch.bfloat16 if bf16_ok else torch.float16
              ),
              bnb_4bit_use_double_quant=True,
          )
        else:
          quant_cfg = bnb_cls(load_in_8bit=True)
        dev_str = str(self.device or "cuda")
        device_map = {"": dev_str} if dev_str.startswith("cuda") else "auto"

      dtype = torch.bfloat16 if self.device != "cpu" else torch.float32
      self._hf_model = load_hf_diarizationlm_model(
          transformers,
          model_str,
          dtype=dtype,
          quantization_config=quant_cfg,
          device_map=device_map,
      )
      if quant_cfg is None:
        self._hf_model.to(self.device)
      self._hf_model.eval()

  def generate_chunk_completion(self, raw_prompt: str) -> str:
    """Generates raw text completion for a single chunk prompt."""
    if self.completion_fn is not None:
      return self.completion_fn(raw_prompt)

    self._ensure_loaded()
    formatted = self.format_model_input(raw_prompt)

    if self._llm_instance is not None:
      if hasattr(self._llm_instance, "tokenize"):
        try:
          prompt_toks = len(
              self._llm_instance.tokenize(formatted.encode("utf-8"))
          )
        except Exception:
          prompt_toks = max(256, int(len(formatted) * 0.35))
      else:
        prompt_toks = max(256, int(len(formatted) * 0.35))
      max_gen_tokens = max(1536, int(prompt_toks * 1.3))
      out = self._llm_instance(
          formatted,
          max_tokens=max_gen_tokens,
          temperature=0.0,
          stop=[self.prompt_config.completion_suffix.strip(), "<turn|>"],
      )
      return alignment.truncate_completion_suffix(
          str(out["choices"][0]["text"]), self.prompt_config.completion_suffix
      )

    if self._hf_model is not None and self._hf_tokenizer is not None:
      import torch

      target_dev = getattr(self._hf_model, "device", self.device)
      inputs = self._hf_tokenizer(formatted, return_tensors="pt").to(
          target_dev
      )
      in_len = int(inputs.input_ids.shape[1])
      stop_strs = [self.prompt_config.completion_suffix.strip(), "<turn|>"]
      stop_strs = [s for s in stop_strs if s]
      with torch.no_grad():
        try:
          out_ids = self._hf_model.generate(
              **inputs,
              max_new_tokens=max(256, int(in_len * 1.3)),
              do_sample=False,
              pad_token_id=self._hf_tokenizer.eos_token_id,
              stop_strings=stop_strs,
              tokenizer=self._hf_tokenizer,
          )
        except TypeError:
          out_ids = self._hf_model.generate(
              **inputs,
              max_new_tokens=max(256, int(in_len * 1.3)),
              do_sample=False,
              pad_token_id=self._hf_tokenizer.eos_token_id,
          )
      comp = self._hf_tokenizer.decode(
          out_ids[0][in_len:], skip_special_tokens=True
      )
      return alignment.truncate_completion_suffix(
          str(comp), self.prompt_config.completion_suffix
      )

    # Identity pass-through when no LLM is configured
    if not self._warned_passthrough:
      warnings.warn(
          "DiarizationLMRefiner has no model or completion_fn configured; "
          "returning input speaker labels unchanged.",
          RuntimeWarning,
      )
      self._warned_passthrough = True
    body = raw_prompt
    if body.endswith(self.prompt_config.prompt_suffix):
      body = body[:-len(self.prompt_config.prompt_suffix)]
    return body + self.prompt_config.completion_suffix

  def refine_utterance(
      self,
      hyp_text: str,
      hyp_spk: str,
      utt_id: str = "utt",
      precomputed_completions: Optional[Sequence[str]] = None,
      use_locality_gate: Optional[bool] = None,
  ) -> Tuple[str, str, List[str]]:
    """Refines speaker sequence and returns (raw_tpst, lg_tpst, completions)."""
    hyp_text_str = "" if hyp_text is None else str(hyp_text)
    hyp_spk_str = "" if hyp_spk is None else str(hyp_spk)
    words = alignment.normalize_text(hyp_text_str).split()
    spks = alignment.speakers_transform(hyp_spk_str.split())
    if not words or len(words) != len(spks):
      return hyp_spk_str, hyp_spk_str, []

    use_bytes = bool(getattr(self.prompt_config, "use_byte_budget", False))
    max_len = (
        int(getattr(self.prompt_config, "max_chunk_bytes", 5400))
        if use_bytes
        else self.prompt_config.emit_input_length
    )
    chunker = alignment.UtteranceChunker(
        max_input_length=max_len,
        max_target_length=(
            max_len if use_bytes else self.prompt_config.emit_target_length
        ),
        prompt_prefix=self.prompt_config.prompt_prefix,
        prompt_suffix=self.prompt_config.prompt_suffix,
        completion_suffix=self.prompt_config.completion_suffix,
        speaker_prefix=self.prompt_config.speaker_prefix,
        speaker_suffix=self.prompt_config.speaker_suffix,
        overlap_words=self.prompt_config.overlap_words,
        use_byte_budget=use_bytes,
    )

    chunks = list(chunker.chunk_utterance_fields(words, spks, utt_id=utt_id))
    if precomputed_completions is not None:
      completions = list(precomputed_completions)
    else:
      completions = [
          self.generate_chunk_completion(ch["prompt"]) for ch in chunks
      ]

    eff_lg = (
        self.prompt_config.use_locality_gate
        if use_locality_gate is None
        else bool(use_locality_gate)
    )
    raw_tpst, lg_tpst = alignment.reconcile_chunk_speakers_hungarian(
        utt_words=words,
        utt_hyp_spks=spks,
        chunk_completions=completions,
        chunker=chunker,
        use_locality_gate=eff_lg,
        max_local_span_words=self.prompt_config.max_local_span_words,
        max_ghost_cluster_words=self.prompt_config.max_ghost_cluster_words,
        max_two_spk_span_words=self.prompt_config.max_two_spk_span_words,
        max_chunk_word_edit_rate=float(
            getattr(self.prompt_config, "max_chunk_word_edit_rate", 0.0)
        ),
    )
    return raw_tpst, lg_tpst, completions

  def refine_transcript(
      self,
      diarized_text: str,
      utt_id: str = "utt",
  ) -> Tuple[str, str]:
    """Refines a speaker-tagged transcript and returns (text, refined_spk)."""
    hyp_text, hyp_spk = alignment.extract_text_and_spk(
        diarized_text,
        speaker_prefix=self.prompt_config.speaker_prefix,
        speaker_suffix=self.prompt_config.speaker_suffix,
    )
    _, lg_tpst, _ = self.refine_utterance(
        hyp_text=hyp_text,
        hyp_spk=hyp_spk,
        utt_id=utt_id,
    )
    return hyp_text, lg_tpst

  def refine_json_dict(
      self, data_dict: Dict[str, Any]
  ) -> Dict[str, Any]:
    """Refines all utterances in a dataset dictionary."""
    out_utts: List[Dict[str, Any]] = []
    for idx, utt in enumerate(data_dict.get("utterances", [])):
      u_copy = dict(utt)
      raw_uid = u_copy.get("utterance_id")
      u_id = f"utt_{idx}" if raw_uid is None else str(raw_uid)
      raw_text = u_copy.get("hyp_text")
      if raw_text is None:
        raw_text = u_copy.get("ref_text")
      h_text = "" if raw_text is None else str(raw_text)
      raw_spk = u_copy.get("hyp_spk")
      if raw_spk is None:
        raw_spk = u_copy.get("ref_spk_degraded")
      h_spk = "" if raw_spk is None else str(raw_spk)
      pre_comp = u_copy.get("completions")
      raw_tpst, lg_tpst, comps = self.refine_utterance(
          hyp_text=h_text,
          hyp_spk=h_spk,
          utt_id=u_id,
          precomputed_completions=pre_comp,
      )
      u_copy["completions"] = comps
      u_copy["hyp_spk_llm_raw"] = raw_tpst
      u_copy["hyp_spk_llm"] = lg_tpst
      out_utts.append(u_copy)
    return {"utterances": out_utts}
