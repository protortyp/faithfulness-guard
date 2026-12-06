from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .guard import DEFAULT_MODEL_ID, VARIANT_FILES, FaithfulnessGuard


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="faithfulness-guard",
        description="Check whether an LLM answer or claim is grounded in a source context.",
    )
    p.add_argument("--context", help="Reference context text.")
    p.add_argument("--context-file", type=Path, help="Read reference context from a UTF-8 text file.")
    p.add_argument("--question", default=None, help="Optional user question.")
    p.add_argument("--answer", help="Generated answer or claim to verify (reads stdin if omitted).")
    p.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"HF model ID or local path (default: {DEFAULT_MODEL_ID}).")
    p.add_argument("--variant", default="fp32", choices=sorted(VARIANT_FILES), help="ONNX precision variant.")
    p.add_argument("--threshold", type=float, default=0.5, help="Faithfulness probability threshold (default: 0.5).")
    p.add_argument("--max-length", type=int, default=2048, help="Max token length (up to 8192).")
    p.add_argument("--sentences", action="store_true", help="Score each sentence in the answer individually.")
    p.add_argument("--json", action="store_true", help="Output JSON.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.context_file is not None:
        context = args.context_file.read_text(encoding="utf-8")
    elif args.context is not None:
        context = args.context
    else:
        print("Error: provide --context or --context-file.", file=sys.stderr)
        return 2

    answer = args.answer if args.answer is not None else sys.stdin.read()
    if not answer.strip():
        print("Error: answer text is empty.", file=sys.stderr)
        return 2

    guard = FaithfulnessGuard(
        model_id_or_path=args.model,
        variant=args.variant,
        threshold=args.threshold,
        max_length=args.max_length,
    )

    if args.sentences:
        results = guard.check_sentences(context, answer, question=args.question)
        if args.json:
            print(json.dumps([asdict(r) for r in results], indent=2))
        else:
            for r in results:
                print(f"[{r.label:10s}] p_faithful={r.score:.4f} | {r.sentence}")
        return 0 if all(r.faithful for r in results) else 1

    res = guard.check(context, answer, question=args.question)
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        print(f"{res.label} (p_faithful={res.score:.4f}, p_hallucination={res.hallucination_score:.4f})")
    return 0 if res.faithful else 1


if __name__ == "__main__":
    raise SystemExit(main())
