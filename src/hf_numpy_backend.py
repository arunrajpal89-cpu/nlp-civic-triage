"""Pure-NumPy BERT encoder using Hugging Face tokenizers + safetensors.

Used as a CPU fallback when PyTorch DLLs are unavailable (e.g. Windows
Application Control), while Colab/Linux environments use native PyTorch.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


PINNED_REVISIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}


class NumpyBertEncoder:
    """Loads a Hugging Face BERT/MiniLM safetensors checkpoint into NumPy."""

    def __init__(self, repo_id: str) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        # Pinned model revision so every clone downloads exactly the same weights (reproducibility).
        rev = PINNED_REVISIONS.get(repo_id)
        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json", revision=rev)
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", revision=rev)
        w_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors", revision=rev)

        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=128)
        self.weights = load_file(w_path)
        self.prefix = "bert." if "bert.embeddings.word_embeddings.weight" in self.weights else ""
        self.num_heads = int(self.config["num_attention_heads"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.hidden_size = int(self.config["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads

    def _w(self, name: str) -> np.ndarray:
        return self.weights[f"{self.prefix}{name}"]

    def encode_tokens(self, text: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return (subword_tokens, token_hidden_states [T, H], mean_pooled [H])."""
        enc = self.tokenizer.encode(text)
        ids = np.array(enc.ids, dtype=np.int64)
        type_ids = np.array(enc.type_ids, dtype=np.int64)
        pos_ids = np.arange(len(ids), dtype=np.int64)

        x = (
            self._w("embeddings.word_embeddings.weight")[ids]
            + self._w("embeddings.position_embeddings.weight")[pos_ids]
            + self._w("embeddings.token_type_embeddings.weight")[type_ids]
        )
        x = _layer_norm(
            x,
            self._w("embeddings.LayerNorm.weight"),
            self._w("embeddings.LayerNorm.bias"),
            eps=float(self.config.get("layer_norm_eps", 1e-12)),
        )

        seq_len = x.shape[0]
        for i in range(self.num_layers):
            p = f"encoder.layer.{i}."
            q = x @ self._w(p + "attention.self.query.weight").T + self._w(p + "attention.self.query.bias")
            k = x @ self._w(p + "attention.self.key.weight").T + self._w(p + "attention.self.key.bias")
            v = x @ self._w(p + "attention.self.value.weight").T + self._w(p + "attention.self.value.bias")

            q = q.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(self.head_dim)
            attn = _softmax(scores, axis=-1) @ v
            attn = attn.transpose(1, 0, 2).reshape(seq_len, self.hidden_size)

            proj = attn @ self._w(p + "attention.output.dense.weight").T + self._w(p + "attention.output.dense.bias")
            x = _layer_norm(
                x + proj,
                self._w(p + "attention.output.LayerNorm.weight"),
                self._w(p + "attention.output.LayerNorm.bias"),
            )

            inter = _gelu(
                x @ self._w(p + "intermediate.dense.weight").T + self._w(p + "intermediate.dense.bias")
            )
            out = inter @ self._w(p + "output.dense.weight").T + self._w(p + "output.dense.bias")
            x = _layer_norm(
                x + out,
                self._w(p + "output.LayerNorm.weight"),
                self._w(p + "output.LayerNorm.bias"),
            )

        pooled = x.mean(axis=0)
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm
        return enc.tokens, x.astype(np.float32), pooled.astype(np.float32)
