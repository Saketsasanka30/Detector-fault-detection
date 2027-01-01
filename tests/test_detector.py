"""Unit tests for causal simulation, feature causality, calibration, and evaluation."""

import numpy as np

from detector.evaluate import evaluate_predictions, run_benchmark
from detector.features import extract_features
from detector.models import IsolationForestDetector, RuleBasedDetector, ZScoreDetector
from detector.simulator import FAULT_TYPES, simulate


def test_simulation_generates_all_fault_types():
    sim = simulate(seed=42, n=6000)
    assert sim.x.shape == (6000,)
    assert sim.y.shape == (6000,)
    assert sim.kind.shape == (6000,)
    present_kinds = {ev.kind for ev in sim.events}
    assert present_kinds == set(FAULT_TYPES)
    assert np.all((sim.y == 0) | (sim.y == 1))


def test_features_are_strictly_causal():
    sim = simulate(seed=7, n=1000)
    f_orig = extract_features(sim.x)

    cutoff = 500
    x_perturbed = sim.x.copy()
    x_perturbed[cutoff + 1 :] += 100.0
    f_pert = extract_features(x_perturbed)

    np.testing.assert_allclose(f_orig[: cutoff + 1], f_pert[: cutoff + 1])


def test_detectors_calibrate_near_target_far():
    sim_tr = simulate(seed=1, n=3000)
    sim_va = simulate(seed=2, n=3000)
    f_tr = extract_features(sim_tr.x)
    f_va = extract_features(sim_va.x)

    target_far = 0.02
    for det in (
        ZScoreDetector(),
        IsolationForestDetector(n_estimators=50, random_state=0),
        RuleBasedDetector(),
    ):
        det.fit(sim_tr.x, f_tr, sim_tr.y)
        det.calibrate(sim_va.x, f_va, sim_va.y, target_far=target_far)
        pred_va = det.predict(sim_va.x, f_va)
        metrics = evaluate_predictions(pred_va, sim_va.y, sim_va.kind, sim_va.events)
        assert abs(metrics["false_alarm_rate"] - target_far) < 0.01


def test_rule_based_catches_stuck_where_zscore_fails():
    res = run_benchmark(
        train_seed=1, val_seed=2, test_seeds=[3, 4, 5], target_far=0.01, n=6000
    )
    z_stuck = res["summary"]["z-score"]["by_fault"]["stuck"]["sample_recall_mean"]
    rb_stuck = res["summary"]["Rule-based checks"]["by_fault"]["stuck"][
        "sample_recall_mean"
    ]
    assert z_stuck < 0.05
    assert rb_stuck > 0.90
