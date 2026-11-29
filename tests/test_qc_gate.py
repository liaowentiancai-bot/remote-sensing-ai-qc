import numpy as np

from tools.eval_qc_gate import SCALE, inject, split_indices
from workbench.qc_gate import FEATURES, LightGate, calibrate_threshold, extract_features, metrics


def test_split_uses_disjoint_fit_indices_and_excludes_demo_holdout():
    parameters = dict(fit_count=11, calibration_count=6, holdout_count=16, seed=11292026, excluded=[0, 4, 7, 12])
    plan = split_indices(1080, 20, **parameters)
    assert (list(map(len, plan.values()))) == [11, 6, 16]
    assert not set(plan["fit"]) & set(plan["calibration"])
    assert set(plan["holdout"]) == set(range(20)) - {0, 4, 7, 12}
    assert plan == split_indices(1080, 20, **parameters)


def test_injections_are_reproducible_and_leave_source_pixels_unchanged():
    y, x = np.mgrid[:64, :64]
    field = (700 + 200 * np.sin(x / 5) + 120 * np.cos(y / 6)).astype(np.float32)
    fused = np.stack([field + i * 10 for i in range(8)])
    original = fused.copy()
    for label in ("unmodified", "seam", "ghost"):
        a, first = inject(fused, label, np.random.default_rng(99))
        b, second = inject(fused, label, np.random.default_rng(99))
        assert np.array_equal(a, b) and first == second
        assert np.array_equal(a, fused) == (label == "unmodified")
        assert first["bbox"] is None if label == "unmodified" else len(first["bbox"]) == 4
        rule, values, _ = extract_features(field[None], fused, a, scale=SCALE)
        assert rule["label"] in {"clear", "seam", "ghost", "uncertain"}
        assert values.shape == (len(FEATURES),) and np.isfinite(values).all()
    assert np.array_equal(fused, original)


def test_gate_learns_direction_and_calibration_minimizes_review_under_budget():
    features = np.zeros((6, len(FEATURES)))
    features[:, 0] = [-3, -2, -1, 1, 2, 3]
    gate = LightGate.fit(features, [0, 0, 0, 1, 1, 1])
    score = gate.scores(features)
    assert np.all(np.diff(score) > 0)
    assert np.allclose(score[[0, 5]], 1 - score[[5, 0]])
    threshold = calibrate_threshold([0.2, 0.3, 0.5, 0.9], [False, True, False, True], [False] * 4)
    assert threshold == 0.3
    assert calibrate_threshold([0.2, 0.3, 0.5, 0.9], [False, True, False, True], [False, True, False, False]) == 0.9


def test_routing_metrics_count_reviewing_controls_separately_from_missing_defects():
    result = metrics([False, True, True, False], [True, True, False, False])
    assert result["manual_candidates"] == 2
    assert result["known_defects_missed"] == 1
    assert result["controls_routed"] == 1
    assert result["workload_reduction_vs_review_all"] == 0.5
