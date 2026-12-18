"""Inference backend for persian-g2p-0.6b supporting HuggingFace and GGUF models."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence


LOGGER = logging.getLogger(__name__)

DEFAULT_G2P_REPO = "mehdi-hf/persian-g2p-0.6b"
G2P_PROMPT_TEMPLATE = (
    "Convert this Persian sentence to phonemes (Repr. 1 with -e/-ye ezafe):\n"
    "{text}\n"
    "Phonemes:"
)


def _llama_supports_gpu() -> bool:
    """Check whether the installed llama-cpp-python wheel has GPU offload support."""
    try:
        import llama_cpp  # type: ignore

        check_fn = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        if callable(check_fn):
            return bool(check_fn())
    except Exception:
        pass
    return False


def _torch_available_gpu() -> str | None:
    """Return 'cuda' or 'mps' when PyTorch detects a usable GPU, else None."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass
    return None


class PersianG2PBackend:
    """Unified wrapper for running persian-g2p-0.6b via Transformers or GGUF (llama.cpp).

    Parameters
    ----------
    model_path_or_repo:
        Either a HuggingFace repository ID (e.g., ``"mehdi-hf/persian-g2p-0.6b"``),
        a local HuggingFace model directory, or a local ``.gguf`` file path.
    gguf_file:
        Optional GGUF filename inside ``model_path_or_repo`` on HuggingFace Hub
        (e.g., ``"persian-g2p-0.6b.Q6_K.gguf"``). When provided, the file is
        downloaded via ``huggingface_hub`` and executed with ``llama-cpp-python``.
    device:
        Target execution device: ``"auto"`` (or ``None``), ``"cpu"``, ``"gpu"``,
        ``"cuda"``, ``"cuda:0"``, or ``"mps"``.
    max_new_tokens:
        Maximum generated phoneme tokens per clause.
    batch_size:
        Batch size for Transformers inference (GGUF processes clauses sequentially).
    n_ctx:
        Context window size for llama.cpp GGUF models.
    n_threads:
        Optional CPU thread count for llama.cpp. Defaults to available CPU cores.
    n_gpu_layers:
        Optional explicit GPU layer offload count for llama.cpp. When ``None``,
        it is inferred from ``device`` (``-1`` for GPU, ``0`` for CPU).
    """

    def __init__(
        self,
        model_path_or_repo: str | Path = DEFAULT_G2P_REPO,
        gguf_file: str | None = None,
        device: str | None = "auto",
        max_new_tokens: int = 256,
        batch_size: int = 8,
        n_ctx: int = 1024,
        n_threads: int | None = None,
        n_gpu_layers: int | None = None,
    ):
        self.model_path_or_repo = str(model_path_or_repo)
        self.gguf_file = gguf_file
        self.requested_device = (device or "auto").strip().lower()
        self.max_new_tokens = max_new_tokens
        self.batch_size = max(1, int(batch_size))
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers

        self.is_gguf = bool(gguf_file) or self.model_path_or_repo.lower().endswith(".gguf")
        self.engine = "gguf" if self.is_gguf else "transformers"
        self.resolved_device = "cpu"

        self._llama = None
        self._model = None
        self._tokenizer = None
        self._torch = None

        if self.is_gguf:
            self._load_gguf()
        else:
            self._load_transformers()

    def _resolve_gguf_path(self) -> Path:
        """Resolve a local GGUF path or download it from HuggingFace Hub."""
        local_candidate = Path(self.model_path_or_repo).expanduser()
        if local_candidate.is_file():
            return local_candidate

        if self.gguf_file:
            local_in_dir = local_candidate / self.gguf_file
            if local_in_dir.is_file():
                return local_in_dir
            try:
                from huggingface_hub import hf_hub_download  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "Downloading a GGUF file from HuggingFace requires 'huggingface_hub'. "
                    "Install it with: pip install huggingface_hub"
                ) from exc

            downloaded = hf_hub_download(
                repo_id=self.model_path_or_repo,
                filename=self.gguf_file,
            )
            return Path(downloaded)

        raise FileNotFoundError(f"GGUF model file not found: {self.model_path_or_repo}")

    def _resolve_gguf_gpu_layers(self) -> tuple[int, str]:
        """Determine n_gpu_layers and resolved_device for llama.cpp."""
        if self.n_gpu_layers is not None:
            resolved = "gpu" if self.n_gpu_layers != 0 else "cpu"
            return self.n_gpu_layers, resolved

        req = self.requested_device
        if req == "cpu":
            return 0, "cpu"

        gpu_supported = _llama_supports_gpu()
        if req == "auto":
            if gpu_supported:
                return -1, "gpu"
            return 0, "cpu"

        if req in {"gpu", "cuda", "mps"} or req.startswith("cuda:"):
            if gpu_supported:
                return -1, req
            LOGGER.warning(
                "Requested device=%r for GGUF, but llama-cpp-python does not report GPU "
                "offload support. Falling back to CPU.",
                req,
            )
            return 0, "cpu"

        raise ValueError(
            f"Unsupported device={self.requested_device!r}. "
            "Use 'auto', 'cpu', 'gpu', 'cuda', or 'mps'."
        )

    def _load_gguf(self) -> None:
        """Initialize the llama.cpp GGUF model."""
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "GGUF models require 'llama-cpp-python'. "
                "Install it with: pip install llama-cpp-python"
            ) from exc

        gguf_path = self._resolve_gguf_path()
        gpu_layers, self.resolved_device = self._resolve_gguf_gpu_layers()
        threads = self.n_threads or max(1, (os.cpu_count() or 2))

        self._llama = Llama(
            model_path=str(gguf_path),
            n_ctx=self.n_ctx,
            n_threads=threads,
            n_gpu_layers=gpu_layers,
            verbose=False,
        )
        LOGGER.info(
            "Loaded GGUF G2P model '%s' on device=%s (n_gpu_layers=%s).",
            gguf_path.name,
            self.resolved_device,
            gpu_layers,
        )

    def _resolve_transformers_device(self) -> str:
        """Determine the PyTorch device for HuggingFace Transformers."""
        req = self.requested_device
        available_gpu = _torch_available_gpu()

        if req == "cpu":
            return "cpu"

        if req == "auto":
            return available_gpu or "cpu"

        if req == "gpu":
            if available_gpu:
                return available_gpu
            LOGGER.warning("Requested device='gpu', but no CUDA/MPS GPU is available. Falling back to CPU.")
            return "cpu"

        if req == "cuda" or req.startswith("cuda:"):
            if available_gpu == "cuda":
                return req
            LOGGER.warning("Requested device=%r, but CUDA is unavailable. Falling back to CPU.", req)
            return "cpu"

        if req == "mps":
            if available_gpu == "mps":
                return "mps"
            LOGGER.warning("Requested device='mps', but MPS is unavailable. Falling back to CPU.")
            return "cpu"

        raise ValueError(
            f"Unsupported device={self.requested_device!r}. "
            "Use 'auto', 'cpu', 'gpu', 'cuda', or 'mps'."
        )

    def _load_transformers(self) -> None:
        """Initialize the HuggingFace Transformers causal LM model."""
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "HuggingFace G2P models require 'torch' and 'transformers'. "
                "Install them with: pip install torch transformers"
            ) from exc

        self._torch = torch
        self.resolved_device = self._resolve_transformers_device()

        if self.resolved_device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.resolved_device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(self.model_path_or_repo)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_path_or_repo,
            torch_dtype=dtype,
        )
        model.to(self.resolved_device)
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        LOGGER.info(
            "Loaded Transformers G2P model '%s' on device=%s (dtype=%s).",
            self.model_path_or_repo,
            self.resolved_device,
            dtype,
        )

    def predict(self, sentences: Sequence[str]) -> list[str]:
        """Convert a sequence of Persian clauses to Repr. 1 phoneme strings."""
        if not sentences:
            return []
        if self.is_gguf:
            return self._predict_gguf(sentences)
        return self._predict_transformers(sentences)

    def __call__(self, sentences: Sequence[str]) -> list[str]:
        return self.predict(sentences)

    def _predict_gguf(self, sentences: Sequence[str]) -> list[str]:
        """Run greedy decoding for each clause via llama.cpp."""
        if self._llama is None:
            raise RuntimeError("GGUF model is not loaded or has already been closed.")

        outputs: list[str] = []
        for sentence in sentences:
            prompt = G2P_PROMPT_TEMPLATE.format(text=sentence)
            response = self._llama(
                prompt,
                max_tokens=self.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                stop=["\n"],
                echo=False,
            )
            raw_text = response["choices"][0]["text"]
            outputs.append(raw_text.strip().split("\n")[0].strip())
        return outputs

    def _predict_transformers(self, sentences: Sequence[str]) -> list[str]:
        """Run batched greedy decoding via HuggingFace Transformers."""
        if self._model is None or self._tokenizer is None or self._torch is None:
            raise RuntimeError("Transformers model is not loaded or has already been closed.")

        torch = self._torch
        outputs: list[str] = []
        items = list(sentences)

        for start in range(0, len(items), self.batch_size):
            batch = items[start:start + self.batch_size]
            prompts = [G2P_PROMPT_TEMPLATE.format(text=s) for s in batch]
            enc = self._tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.resolved_device)

            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                generated = self._model.generate(
                    enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    do_sample=False,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )

            decoded = self._tokenizer.batch_decode(
                generated[:, prompt_len:],
                skip_special_tokens=True,
            )
            outputs.extend(text.strip().split("\n")[0].strip() for text in decoded)

        return outputs

    def close(self) -> None:
        """Release loaded model resources."""
        if self._llama is not None:
            close_fn = getattr(self._llama, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._llama = None

        if self._model is not None:
            self._model = None
            self._tokenizer = None
            if self._torch is not None and self.resolved_device.startswith("cuda"):
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass