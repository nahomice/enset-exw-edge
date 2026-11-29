"""Unit tests for the expanded edge model architecture family."""

import numpy as np
import pytest

from exw.models import (
    count_params,
    estimate_macs,
    get_model,
    list_models,
    model_summary_dict,
)

pytestmark = pytest.mark.tf


@pytest.mark.parametrize("name", list_models())
def test_model_instantiation_and_budget(name):
    m = get_model(name, size=96)
    assert m is not None
    params = count_params(m)
    assert params < 200_000, f"Model {name} exceeds parameter budget: {params}"
    assert params > 5_000, f"Model {name} suspiciously small: {params}"

    summary = model_summary_dict(m)
    assert summary["fits_fpga_budget"] is True
    assert summary["macs"] > 0
    assert summary["mflops"] > 0

    # Test forward pass with dummy tensor
    dummy = np.zeros((1, 96, 96, 3), dtype=np.float32)
    out = m(dummy)
    assert out.shape == (1, 3)


def test_invalid_model_name():
    with pytest.raises(ValueError, match="Unknown model architecture"):
        get_model("nonexistent_arch")


@pytest.mark.parametrize("name", ["nano", "base", "wide", "k5", "deep"])
def test_all_models_quantize_and_match_golden(name, tmp_path):
    from exw.golden import GoldenModel
    from exw.quantize import convert_int8, make_interpreter, run_int8

    rng = np.random.default_rng(42)
    m = get_model(name, size=96)
    m.set_weights([w + rng.normal(0, 0.05, w.shape).astype(w.dtype) for w in m.get_weights()])
    calib = rng.integers(0, 256, (16, 96, 96, 3), dtype=np.uint8)

    tflite_path = tmp_path / f"{name}_int8.tflite"
    blob = convert_int8(m, calib, tflite_path)

    # Check only supported ops appear in graph
    ops = {o["op_name"] for o in make_interpreter(blob, True)._get_ops_details()}
    compute = {"CONV_2D", "DEPTHWISE_CONV_2D", "AVERAGE_POOL_2D", "RESHAPE", "FULLY_CONNECTED"}
    plumbing = {"SHAPE", "STRIDED_SLICE", "PACK"}
    assert ops <= compute | plumbing, f"Unsupported op in {name}: {ops}"

    # Verify bit-exact equality with GoldenModel
    test_tiles = rng.integers(0, 256, (4, 96, 96, 3), dtype=np.uint8)
    ref = run_int8(make_interpreter(blob, True), test_tiles)
    gold = GoldenModel(blob).forward_tiles(test_tiles)
    assert np.array_equal(gold, ref), f"Bit-exact mismatch on model {name}"
