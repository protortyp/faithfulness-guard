from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_MODEL_ID = "christianengel/faithfulness-guard-32m"
VARIANT_FILES = {
    "fp32": "onnx/model.onnx",
    "fp16": "onnx/model_fp16.onnx",
    "w8a32": "onnx/model_w8a32.onnx",
}

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|Inc|Ltd|Corp|Co|No|Fig|Eq|Sec|Vol|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K)\.$",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class FaithfulnessResult:
    faithful: bool
    score: float
    hallucination_score: float
    label: str


@dataclass(frozen=True)
class SentenceResult:
    sentence: str
    faithful: bool
    score: float
    hallucination_score: float
    label: str


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    if not raw_parts:
        return [text]
    merged: list[str] = [raw_parts[0]]
    for part in raw_parts[1:]:
        if _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _softmax_faithful_prob(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return probs[:, 1]


class FaithfulnessGuard:
    """Lightweight ONNX Runtime wrapper for christianengel/faithfulness-guard-32m.

    Evaluates whether a generated answer or claim is grounded in a provided context
    up to 8,192 tokens without requiring PyTorch.
    """

    def __init__(
        self,
        model_id_or_path: str | Path = DEFAULT_MODEL_ID,
        variant: str = "fp32",
        threshold: float = 0.5,
        max_length: int = 2048,
        providers: Sequence[str] | None = None,
    ) -> None:
        if variant not in VARIANT_FILES:
            raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(VARIANT_FILES)}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.threshold = float(threshold)
        self.max_length = int(max_length)
        self.variant = variant

        model_path, tok_path = self._resolve_files(model_id_or_path, variant)
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length, strategy="only_first")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 50283
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

        if providers is None:
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(model_path), providers=list(providers))

    @staticmethod
    def _resolve_files(model_id_or_path: str | Path, variant: str) -> tuple[Path, Path]:
        local = Path(model_id_or_path)
        if local.exists():
            onnx_file = local / VARIANT_FILES[variant]
            tok_file = local / "tokenizer.json"
            if not onnx_file.exists():
                raise FileNotFoundError(f"Missing ONNX file: {onnx_file}")
            if not tok_file.exists():
                raise FileNotFoundError(f"Missing tokenizer.json: {tok_file}")
            return onnx_file, tok_file

        repo_id = str(model_id_or_path)
        onnx_file = Path(hf_hub_download(repo_id=repo_id, filename=VARIANT_FILES[variant]))
        tok_file = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))
        return onnx_file, tok_file

    @staticmethod
    def _format_context(context: str, question: str | None = None) -> str:
        ctx = context.strip()
        if question and question.strip():
            return f"{ctx}\n\nQuestion: {question.strip()}"
        return ctx

    def check_batch(
        self,
        pairs: Iterable[tuple[str, str]],
        threshold: float | None = None,
    ) -> list[FaithfulnessResult]:
        pair_list = [(c.strip(), a.strip()) for c, a in pairs]
        if not pair_list:
            return []

        encodings = self.tokenizer.encode_batch(pair_list)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        logits = self.session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        probs = _softmax_faithful_prob(logits.astype(np.float32))
        thr = self.threshold if threshold is None else float(threshold)

        results: list[FaithfulnessResult] = []
        for p in probs:
            score = float(p)
            faithful = score >= thr
            results.append(
                FaithfulnessResult(
                    faithful=faithful,
                    score=score,
                    hallucination_score=float(1.0 - score),
                    label="FAITHFUL" if faithful else "UNFAITHFUL",
                )
            )
        return results

    def check(
        self,
        context: str,
        answer: str,
        question: str | None = None,
        threshold: float | None = None,
    ) -> FaithfulnessResult:
        ctx = self._format_context(context, question)
        return self.check_batch([(ctx, answer)], threshold=threshold)[0]

    def check_sentences(
        self,
        context: str,
        answer: str,
        question: str | None = None,
        threshold: float | None = None,
    ) -> list[SentenceResult]:
        sentences = split_sentences(answer)
        if not sentences:
            return []
        ctx = self._format_context(context, question)
        scores = self.check_batch([(ctx, s) for s in sentences], threshold=threshold)
        return [
            SentenceResult(
                sentence=s,
                faithful=r.faithful,
                score=r.score,
                hallucination_score=r.hallucination_score,
                label=r.label,
            )
            for s, r in zip(sentences, scores)
        ]
