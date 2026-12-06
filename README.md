# faithfulness-guard

Fast, local, PyTorch-free Python package & CLI for **`christianengel/faithfulness-guard-32m`** — a **32M-parameter, 8,192-token Apache-2.0 RAG hallucination & groundedness detector** powered by ONNX Runtime.

- **Model (Apache-2.0):** [huggingface.co/christianengel/faithfulness-guard-32m](https://huggingface.co/christianengel/faithfulness-guard-32m)
- **Live Browser Demo (WebGPU / WASM):** [huggingface.co/spaces/christianengel/faithfulness-guard-32m-demo](https://huggingface.co/spaces/christianengel/faithfulness-guard-32m-demo)

## Why `faithfulness-guard`?

- **3.4x smaller & 7.0x faster** than Vectara HHEM-2.1-Open (`1.81 ms` on RTX 3090 FP16, `57.96 ms` on CPU W8A32 at 512 tokens)
- **Stronger zero-shot OOD & RAGTruth accuracy:** `0.8411` AUROC on 100% zero-shot OOD `Kicaulah` (vs `0.7426` for HHEM-2.1) and `0.8748` AUROC on official locked `RAGTruth` (`n=2,700`, vs `0.8361`)
- **Zero PyTorch dependency** — runs purely on `onnxruntime` + `tokenizers` + `numpy`
- **Sentence-level attribution** (`check_sentences` / `--sentences`) to pinpoint the exact hallucinated sentence inside a multi-sentence RAG response

## Installation

```bash
# Install CLI globally with uv:
uv tool install git+https://github.com/protortyp/faithfulness-guard.git

# Or add as a project dependency:
uv add git+https://github.com/protortyp/faithfulness-guard.git
```

## Python Usage

```python
from faithfulness_guard import FaithfulnessGuard

guard = FaithfulnessGuard(variant="w8a32")  # "fp32", "fp16", or "w8a32"

context = (
    "Dr. Elena Vance led the battery chemistry division at Voltix Labs in Munich "
    "from 2019 to 2024, while Marcus Chen headed firmware engineering."
)

res = guard.check(context, "Marcus Chen led the battery chemistry division at Voltix Labs.")
print(res)
# FaithfulnessResult(faithful=False, score=0.4803, hallucination_score=0.5197, label='UNFAITHFUL')

# Sentence-by-sentence hallucination localization:
for s in guard.check_sentences(
    context,
    "Dr. Elena Vance led battery chemistry at Voltix Labs in Munich. The division employed 4,000 engineers in Tokyo."
):
    print(f"[{s.label:10s}] {s.score:.4f} | {s.sentence}")
```

## CLI Usage

```bash
# Single answer check (exit code 0 if faithful, 1 if unfaithful)
faithfulness-guard \
  --context "Refunds are available within 30 days if the key has not been activated." \
  --answer "You can get a refund within 60 days even after activating the key."

# Sentence-level JSON output for RAG pipelines & CI gates
faithfulness-guard \
  --context-file context.txt \
  --answer "Dr. Elena Vance led battery chemistry in Munich. The division had 4,000 engineers in Tokyo." \
  --sentences --json
```

## Development

```bash
uv sync --extra dev
uv run pytest
```

## License

Apache-2.0
