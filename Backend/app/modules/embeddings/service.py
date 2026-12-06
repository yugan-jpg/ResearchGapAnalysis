from concurrent.futures import Future
from functools import lru_cache
import math
from threading import Lock, Thread
import time
from typing import Protocol, Sequence

from app.core.config import get_settings
from app.modules.embeddings.errors import EmbeddingDeadline, EmbeddingDimensionError, EmbeddingModelError, EmbeddingUnavailable


class SentenceEncoder(Protocol):
    def encode(self, sentences: Sequence[str], **kwargs: object) -> object: ...


def cosine_similarity(left: list[float], right: list[float]) -> float:
    denominator = math.hypot(*left) * math.hypot(*right)
    if not math.isfinite(denominator) or denominator == 0:
        raise EmbeddingModelError("The embedding model returned an invalid comparison vector.")
    value = sum(a * b for a, b in zip(left, right, strict=True)) / denominator
    return max(-1.0, min(1.0, value))


class LocalEmbeddingService:
    """CPU-friendly wrapper around a lazily loaded sentence-transformers model."""

    def __init__(
        self,
        model_name: str,
        dimensions: int,
        batch_size: int,
        device: str = "cpu",
        model: SentenceEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.device = device
        self._model = model
        self._initialization_lock = Lock()
        self._initialization: Future | None = None
        self._encoder_slot = Lock()

    @property
    def readiness(self):
        with self._initialization_lock:
            if self._model is not None:
                return "ready"
            if self._initialization is None:
                return "cold"
            return "failed" if self._initialization.done() else "loading"

    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device=self.device)

    def ensure_ready(self, wait_seconds=None) -> SentenceEncoder:
        with self._initialization_lock:
            if self._model is not None:
                return self._model
            future = self._initialization
            owner = future is None or future.done()
            if owner:
                future = self._initialization = Future()
        if owner:
            if wait_seconds is None:
                self._initialize(future)
            else:
                try:
                    Thread(target=self._initialize, args=(future,), daemon=True, name="embedding-initialization").start()
                except RuntimeError:
                    future.set_exception(EmbeddingUnavailable("The local embedding loader could not start."))
        try:
            return future.result(timeout=wait_seconds)
        except TimeoutError as error:
            raise EmbeddingUnavailable("Local embedding initialization has not finished.") from error

    def _initialize(self, future):
        try:
            model = self._load_model()
        except Exception:
            future.set_exception(EmbeddingUnavailable("The local embedding model could not be loaded."))
        else:
            with self._initialization_lock:
                self._model = model
            future.set_result(model)

    @property
    def model(self) -> SentenceEncoder:
        return self.ensure_ready()

    def embed_texts_until(self, texts, deadline, *, clock=time.monotonic):
        """Wait for one shared encoder slot and leave in-flight native work to finish."""
        remaining = deadline - clock()
        if remaining <= 0 or not self._encoder_slot.acquire(timeout=remaining):
            raise EmbeddingDeadline("The retrieval deadline elapsed while waiting for the encoder.")
        if clock() >= deadline:
            self._encoder_slot.release()
            raise EmbeddingDeadline("The retrieval deadline elapsed before encoding.")
        future = Future()

        def encode():
            try:
                result = self._encode(self.model, texts)
            except Exception as error:
                future.set_exception(error)
            else:
                future.set_result(result)
            finally:
                self._encoder_slot.release()

        try:
            Thread(target=encode, daemon=True, name="embedding-encode").start()
        except RuntimeError:
            self._encoder_slot.release()
            raise
        try:
            return future.result(timeout=max(0.0, deadline - clock()))
        except TimeoutError as error:
            raise EmbeddingDeadline("The retrieval deadline elapsed while encoding.") from error

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self.model
        with self._encoder_slot:
            return self._encode(model, texts)

    def _encode(self, model, texts):
        try:
            vectors = model.encode(
                list(texts),
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            values = vectors.tolist() if hasattr(vectors, "tolist") else vectors
        except EmbeddingModelError:
            raise
        except Exception as error:
            raise EmbeddingModelError("The local embedding model could not encode the supplied text.") from error

        if len(values) != len(texts):
            raise EmbeddingModelError("The embedding model returned an unexpected number of vectors.")
        normalized_vectors: list[list[float]] = []
        for vector in values:
            if len(vector) != self.dimensions:
                raise EmbeddingDimensionError(
                    f"The embedding model returned {len(vector)} dimensions; expected {self.dimensions}."
                )
            normalized_vectors.append([float(value) for value in vector])
        return normalized_vectors


_service_lock = Lock()


def get_embedding_service() -> LocalEmbeddingService:
    with _service_lock:
        return _cached_embedding_service()


@lru_cache
def _cached_embedding_service() -> LocalEmbeddingService:
    settings = get_settings()
    return LocalEmbeddingService(
        model_name=settings.embedding_model_name,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
    )
