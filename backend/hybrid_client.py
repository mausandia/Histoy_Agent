"""
Hybrid AI client: tries Ollama (local) first, falls back to Anthropic API.
M1 16GB recommended models:
  - text:      llama3.2:3b (fast) | llama3.2:8b (quality)
  - embeddings: nomic-embed-text
  - fallback:  claude-haiku-4-5-20251001 | claude-sonnet-4-6
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import anthropic
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

DEFAULT_LOCAL_MODEL = os.getenv("LOCAL_MODEL", "llama3.2:3b")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DEFAULT_CLOUD_MODEL = os.getenv("CLOUD_MODEL", "claude-haiku-4-5-20251001")


@dataclass
class GenerationResult:
    text: str
    model: str
    provider: str  # "ollama" | "anthropic"
    latency_ms: float
    tokens_estimated: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class EmbeddingResult:
    vector: list[float]
    model: str
    provider: str
    latency_ms: float
    dimensions: int = 0


class HybridClient:
    """
    Tries Ollama first. Falls back to Anthropic if Ollama is unavailable
    or if force_cloud=True is passed.
    """

    def __init__(
        self,
        local_model: str = DEFAULT_LOCAL_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        cloud_model: str = DEFAULT_CLOUD_MODEL,
    ):
        self.local_model = local_model
        self.embed_model = embed_model
        self.cloud_model = cloud_model
        self._anthropic: Optional[anthropic.Anthropic] = None
        self._ollama_available: Optional[bool] = None

    def _get_anthropic(self) -> anthropic.Anthropic:
        if self._anthropic is None:
            if not ANTHROPIC_API_KEY:
                raise RuntimeError("ANTHROPIC_API_KEY not set in .env")
            self._anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        return self._anthropic

    def _check_ollama(self) -> bool:
        if self._ollama_available is None:
            try:
                r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
                self._ollama_available = r.status_code == 200
            except Exception:
                self._ollama_available = False
        return self._ollama_available

    # ── Text generation ──────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        force_cloud: bool = False,
    ) -> GenerationResult:
        if not force_cloud and self._check_ollama():
            return self._generate_ollama(prompt, system, max_tokens)
        return self._generate_anthropic(prompt, system, max_tokens)

    def _generate_ollama(self, prompt: str, system: str, max_tokens: int) -> GenerationResult:
        payload = {
            "model": self.local_model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        t0 = time.perf_counter()
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        latency = (time.perf_counter() - t0) * 1000
        return GenerationResult(
            text=data["response"],
            model=self.local_model,
            provider="ollama",
            latency_ms=round(latency, 1),
            tokens_estimated=data.get("eval_count", 0),
        )

    def _generate_anthropic(self, prompt: str, system: str, max_tokens: int) -> GenerationResult:
        client = self._get_anthropic()
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": self.cloud_model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        t0 = time.perf_counter()
        response = client.messages.create(**kwargs)
        latency = (time.perf_counter() - t0) * 1000
        text = response.content[0].text
        return GenerationResult(
            text=text,
            model=self.cloud_model,
            provider="anthropic",
            latency_ms=round(latency, 1),
            tokens_estimated=response.usage.output_tokens,
            metadata={"input_tokens": response.usage.input_tokens},
        )

    # ── Embeddings ───────────────────────────────────────────────────────────

    def embed(self, text: str, force_cloud: bool = False) -> EmbeddingResult:
        if not force_cloud and self._check_ollama():
            return self._embed_ollama(text)
        return self._embed_anthropic_voyage(text)

    def embed_batch(self, texts: list[str], force_cloud: bool = False) -> list[EmbeddingResult]:
        return [self.embed(t, force_cloud=force_cloud) for t in texts]

    def _embed_ollama(self, text: str) -> EmbeddingResult:
        payload = {"model": self.embed_model, "prompt": text}
        t0 = time.perf_counter()
        r = requests.post(f"{OLLAMA_BASE_URL}/api/embeddings", json=payload, timeout=30)
        r.raise_for_status()
        vector = r.json()["embedding"]
        latency = (time.perf_counter() - t0) * 1000
        return EmbeddingResult(
            vector=vector,
            model=self.embed_model,
            provider="ollama",
            latency_ms=round(latency, 1),
            dimensions=len(vector),
        )

    def _embed_anthropic_voyage(self, text: str) -> EmbeddingResult:
        # Try voyageai SDK if installed (pip install voyageai)
        try:
            import voyageai
            vo = voyageai.Client()
            t0 = time.perf_counter()
            result = vo.embed([text], model="voyage-2")
            vector = result.embeddings[0]
            latency = (time.perf_counter() - t0) * 1000
            return EmbeddingResult(
                vector=vector, model="voyage-2", provider="voyage",
                latency_ms=round(latency, 1), dimensions=len(vector),
            )
        except ImportError:
            pass

        # Deterministic numpy fallback: bag-of-words hashed into 768 dims, L2-normalized.
        # Lower quality than a real model but functional when Ollama is also unavailable.
        import hashlib
        import numpy as np
        t0 = time.perf_counter()
        dims = 768
        vec = np.zeros(dims, dtype=np.float32)
        for word in text.lower().split():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % dims] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        latency = (time.perf_counter() - t0) * 1000
        return EmbeddingResult(
            vector=vec.tolist(), model="numpy-bow-768d", provider="numpy",
            latency_ms=round(latency, 1), dimensions=dims,
        )

    # ── Convenience ──────────────────────────────────────────────────────────

    def status(self) -> dict:
        ollama_ok = self._check_ollama()
        anthropic_ok = bool(ANTHROPIC_API_KEY)
        return {
            "ollama": {"available": ollama_ok, "model": self.local_model, "url": OLLAMA_BASE_URL},
            "anthropic": {"available": anthropic_ok, "model": self.cloud_model},
            "active_provider": "ollama" if ollama_ok else ("anthropic" if anthropic_ok else "none"),
        }


# Singleton for module-level use
client = HybridClient()
