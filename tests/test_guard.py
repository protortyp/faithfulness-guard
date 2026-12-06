import os
from pathlib import Path

import pytest

from faithfulness_guard import FaithfulnessGuard
from faithfulness_guard.guard import split_sentences


def test_split_sentences_basic():
    text = "Dr. Elena Vance reported 14% YoY growth in the U.S. market. Operating income reached $6.1M! No layoffs occurred."
    assert split_sentences(text) == [
        "Dr. Elena Vance reported 14% YoY growth in the U.S. market.",
        "Operating income reached $6.1M!",
        "No layoffs occurred.",
    ]


def test_invalid_variant_raises():
    with pytest.raises(ValueError, match="Unsupported variant"):
        FaithfulnessGuard(model_id_or_path=".", variant="int4")


def test_invalid_threshold_raises():
    with pytest.raises(ValueError, match="threshold"):
        FaithfulnessGuard(model_id_or_path=".", threshold=1.5)


LOCAL_MODEL = os.environ.get("FAITHFULNESS_GUARD_LOCAL_MODEL")


@pytest.mark.skipif(not LOCAL_MODEL or not Path(LOCAL_MODEL).exists(), reason="Set FAITHFULNESS_GUARD_LOCAL_MODEL for ONNX integration test")
def test_onnx_inference_faithful_vs_hallucinated():
    guard = FaithfulnessGuard(model_id_or_path=LOCAL_MODEL, variant="fp32", providers=["CPUExecutionProvider"])

    ctx = "Dr. Elena Vance led the battery chemistry division at Voltix Labs in Munich from 2019 to 2024, while Marcus Chen headed firmware."
    res_good = guard.check(ctx, "From 2019 to 2024, Dr. Elena Vance headed Voltix Labs battery chemistry division in Munich.")
    res_bad = guard.check(ctx, "Marcus Chen led the battery chemistry division at Voltix Labs in Munich from 2019 to 2024.")

    assert res_good.faithful is True
    assert res_good.label == "FAITHFUL"
    assert res_bad.faithful is False
    assert res_bad.label == "UNFAITHFUL"
    assert res_good.score > res_bad.score

    sent_res = guard.check_sentences(
        ctx,
        "Dr. Elena Vance led battery chemistry at Voltix Labs in Munich from 2019 to 2024. The division employed 4,000 engineers in Tokyo.",
    )
    assert len(sent_res) == 2
    assert sent_res[0].score > sent_res[1].score
    assert sent_res[1].faithful is False
