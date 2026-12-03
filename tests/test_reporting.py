from __future__ import annotations

import numpy as np
import pandas as pd

from hardinge_high_flow.config import load_config
from hardinge_high_flow.reporting import (
    calibration_diagnostic_table,
    canonicalize_metric_names,
    constant_decision_threshold,
    diagnostic_tables,
    event_definition_sensitivity,
    joint_event_bootstrap_intervals,
    leave_one_year_out_sensitivity,
    recompute_prediction_metrics,
    summarize_metrics,
)


def test_metric_name_migration_is_explicit() -> None:
    legacy = pd.DataFrame(
        {
            "pr_auc": [0.7],
            "pr_auc_ci_low": [0.6],
            "metric": ["pr_auc"],
        }
    )
    migrated = canonicalize_metric_names(legacy)
    assert list(migrated.columns) == [
        "average_precision",
        "average_precision_ci_low",
        "metric",
    ]
    assert migrated.loc[0, "metric"] == "average_precision"


def test_threshold_is_not_averaged_across_prediction_rows() -> None:
    frame = pd.DataFrame({"threshold": np.repeat(0.999, 1_801)})
    assert frame["threshold"].mean() > 0.999
    assert constant_decision_threshold(frame) == 0.999


def test_persistence_events_at_threshold_remain_detected(project_root) -> None:
    config = load_config(project_root / "configs" / "default.yaml")
    dates = pd.date_range("2020-01-01", periods=1_801, freq="D")
    labels = np.zeros(len(dates), dtype=int)
    labels[100:103] = 1
    probabilities = np.full(len(dates), 0.001)
    probabilities[labels == 1] = 0.999
    predictions = pd.DataFrame(
        {
            "model": "persistence",
            "horizon_days": 1,
            "seed": 0,
            "issue_date": dates - pd.Timedelta(days=1),
            "target_date": dates,
            "target_high_flow": labels,
            "target_value": 10_000 + labels * 40_000,
            "probability": probabilities,
            "threshold": 0.999,
        }
    )
    _, _, magnitude, events = diagnostic_tables(predictions, config)
    assert events["detected"].all()
    assert (magnitude["detection_rate"] == 1.0).all()


def test_sensitivity_tables_preserve_declared_event_definitions(project_root) -> None:
    config = load_config(project_root / "configs" / "default.yaml")
    dates = pd.date_range("2019-01-01", "2023-12-31", freq="D")
    labels = (dates.month == 8).astype(int)
    probabilities = np.where(labels == 1, 0.8, 0.05)
    predictions = pd.DataFrame(
        {
            "model": "random_forest",
            "horizon_days": 1,
            "seed": 42,
            "issue_date": dates - pd.Timedelta(days=1),
            "target_date": dates,
            "target_high_flow": labels,
            "target_value": 10_000 + labels * 40_000,
            "probability": probabilities,
            "threshold": 0.5,
        }
    )
    event_table = event_definition_sensitivity(predictions, config)
    assert set(event_table["allowed_intervening_negative_days"]) == {0, 1, 2}
    assert event_table.loc[event_table["primary_definition"], "allowed_intervening_negative_days"].item() == 0
    omitted = leave_one_year_out_sensitivity(predictions, config)
    assert set(omitted["omitted_year"]) == {2019, 2020, 2021, 2022, 2023}
    calibration = calibration_diagnostic_table(predictions, config)
    assert calibration["calibration_interval_clusters"].item() == 5
    base_metrics = pd.DataFrame(
        {
            "model": ["random_forest"],
            "horizon_days": [1],
            "seed": [42],
            "average_precision": [0.9],
            "f1": [0.9],
            "recall": [0.9],
            "precision": [0.9],
            "brier_score": [0.05],
            "false_alarm_ratio": [0.1],
        }
    )
    recomputed = recompute_prediction_metrics(base_metrics, predictions, config)
    assert recomputed["pre_onset_detected_events"].item() == 5
    assert "false_alarm_days" in recomputed.columns
    assert "event_detection_rate_ci_low" in recomputed.columns
    summarized = summarize_metrics(recomputed)
    assert "false_alarm_max_duration_days_max" in summarized.columns


def test_joint_event_bootstrap_and_all_learned_calibration(project_root) -> None:
    config = load_config(project_root / "configs" / "default.yaml")
    dates = pd.date_range("2019-01-01", "2023-12-31", freq="D")
    labels = (dates.month == 8).astype(int)
    frames = []
    for seed, prob_hi in ((42, 0.8), (123, 0.7)):
        frames.append(
            pd.DataFrame(
                {
                    "model": "gru",
                    "horizon_days": 1,
                    "seed": seed,
                    "issue_date": dates - pd.Timedelta(days=1),
                    "target_date": dates,
                    "target_high_flow": labels,
                    "target_value": 10_000 + labels * 40_000,
                    "probability": np.where(labels == 1, prob_hi, 0.05),
                    "threshold": 0.5,
                }
            )
        )
    preds = pd.concat(frames, ignore_index=True)
    cal = calibration_diagnostic_table(preds, config)
    assert len(cal) == 2
    joint = joint_event_bootstrap_intervals(preds, config)
    assert len(joint) == 1
    assert joint["runs"].item() == 2
    assert joint["joint_bootstrap_iterations"].item() == 1000
    assert 3.0 <= joint["joint_bootstrap_mean_distinct_years"].item() <= 4.0
    assert joint["joint_event_detection_rate_ci_low"].item() <= joint["joint_event_detection_rate_ci_high"].item()
