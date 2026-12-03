# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the decoupled 2D context-aware Adaptive Verification cost model."""

from __future__ import annotations

import numpy as np
import pytest

from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    DecoupledCostTables,
    _build_1d_cost_table,
    build_cost_tables_from_curves,
)


def test_build_1d_cost_table_step_below_and_smooth_above_cudagraph_limit():
    curve = [(1, 5.0), (8, 6.0), (16, 8.0), (32, 14.0), (64, 26.0)]
    table = _build_1d_cost_table(limit=80, curve=curve, cudagraph_limit=16)

    # Below cudagraph_limit=16: step function (pads up to next capture bucket)
    assert table[1] == pytest.approx(5.0)
    assert table[2] == pytest.approx(6.0)
    assert table[8] == pytest.approx(6.0)
    assert table[9] == pytest.approx(8.0)
    assert table[16] == pytest.approx(8.0)

    # Above cudagraph_limit=16: smooth linear interpolation between profiled points
    assert table[32] == pytest.approx(14.0)
    assert table[48] == pytest.approx(20.0)
    assert table[64] == pytest.approx(26.0)
    # Linear extrapolation past the final profiled point (slope = 12 / 32 = 0.375)
    assert table[80] == pytest.approx(26.0 + 0.375 * 16)


def test_decoupled_cost_tables_context_interpolation_and_clamping():
    max_reqs = 64
    max_toks = 512
    pure_verify = np.linspace(9.0, 49.0, max_toks + 1)
    draft_low = np.full(max_reqs + 1, 5.0)
    draft_high = np.full(max_reqs + 1, 15.0)
    attn_kv_low = np.full(max_reqs + 1, 0.5)
    attn_kv_high = np.full(max_reqs + 1, 4.5)

    tables = DecoupledCostTables(
        ctx_low=256,
        ctx_high=4096,
        pure_verify=pure_verify,
        draft_low=draft_low,
        draft_high=draft_high,
        attn_kv_low=attn_kv_low,
        attn_kv_high=attn_kv_high,
    )

    # Clamped at ctx_low when mean_ctx < ctx_low
    c_short = tables.step_costs(
        num_reqs=16, mean_ctx=64.0, num_non_draft_tokens=16, max_draft_budget=112
    )
    assert c_short.shape == (113,)
    assert c_short[0] == pytest.approx(5.0 + 0.5 + pure_verify[16])
    assert c_short[-1] == pytest.approx(5.0 + 0.5 + pure_verify[128])

    # Midpoint interpolation (alpha = 0.5)
    mid_ctx = (256 + 4096) / 2.0
    c_mid = tables.step_costs(
        num_reqs=16, mean_ctx=mid_ctx, num_non_draft_tokens=16, max_draft_budget=112
    )
    assert c_mid[0] == pytest.approx(10.0 + 2.5 + pure_verify[16])

    # Clamped at ctx_high when mean_ctx > ctx_high
    c_long = tables.step_costs(
        num_reqs=16, mean_ctx=16384.0, num_non_draft_tokens=16, max_draft_budget=112
    )
    assert c_long[0] == pytest.approx(15.0 + 4.5 + pure_verify[16])

    # Key physical invariant: marginal cost of adding draft budget b is
    # invariant to context length L because draft(B,L) + attn_kv(B,L) cancel out.
    np.testing.assert_allclose(c_short - c_short[0], c_long - c_long[0])


def test_decoupled_cost_tables_degenerate_equal_ctx_anchors():
    pure_verify = np.linspace(10.0, 20.0, 65)
    zeros = np.zeros(17)
    ones = np.ones(17)
    tables = DecoupledCostTables(
        ctx_low=256,
        ctx_high=256,
        pure_verify=pure_verify,
        draft_low=ones * 4.0,
        draft_high=ones * 9.0,
        attn_kv_low=zeros,
        attn_kv_high=ones,
    )
    c = tables.step_costs(
        num_reqs=8, mean_ctx=512.0, num_non_draft_tokens=8, max_draft_budget=16
    )
    # When ctx_high == ctx_low, alpha=0 -> uses low anchor without division by zero
    assert c[0] == pytest.approx(4.0 + pure_verify[8])


def test_legacy_build_cost_tables_backward_compatible():
    draft_curve = [(1, 5.0), (16, 7.0), (64, 10.0)]
    verify_curve = [(1, 9.0), (128, 18.0), (512, 45.0)]
    d_tab, v_tab = build_cost_tables_from_curves(
        draft_curve, verify_curve, max_num_reqs=64, max_batch_tokens=512, cudagraph_limit=512
    )
    assert d_tab.shape == (65,)
    assert v_tab.shape == (513,)
    assert np.all(np.diff(d_tab) >= 0)
    assert np.all(np.diff(v_tab) >= 0)


def test_step_timing_sample_default_context_len_backward_compatible():
    s_legacy = StepTimingSample(10.0, 5.0, 128, 16, True)
    assert s_legacy.context_len == 0
    s_ctx = StepTimingSample(10.0, 5.0, 128, 16, True, context_len=256)
    assert s_ctx.context_len == 256
