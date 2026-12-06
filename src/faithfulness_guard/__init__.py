"""Fast local RAG faithfulness & hallucination detector powered by ONNX Runtime."""

from .guard import FaithfulnessGuard, FaithfulnessResult, SentenceResult

__all__ = ["FaithfulnessGuard", "FaithfulnessResult", "SentenceResult"]
__version__ = "0.1.0"
