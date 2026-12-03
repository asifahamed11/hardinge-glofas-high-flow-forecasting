"""Rare-event calibration, metrics, and uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class SigmoidCalibrator:
    coefficient: float
    intercept: float

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        calibrated_logits = self.coefficient * logits + self.intercept
        return 1 / (1 + np.exp(-calibrated_logits))


def fit_sigmoid_calibrator(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> SigmoidCalibrator:
    labels = np.asarray(labels, dtype=int)
    if np.unique(labels).size != 2:
        raise ValueError("Calibration labels must contain both classes.")
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(solver="lbfgs", max_iter=1_000)
    model.fit(logits, labels)
    return SigmoidCalibrator(
        coefficient=float(model.coef_[0, 0]),
        intercept=float(model.intercept_[0]),
    )


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float:
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    error = 0.0
    for bin_index in range(bins):
        mask = assignments == bin_index
        if not mask.any():
            continue
        error += mask.mean() * abs(probabilities[mask].mean() - labels[mask].mean())
    return float(error)


def reliability_points(
    labels: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    rows = []
    for bin_index in range(bins):
        mask = assignments == bin_index
        if not mask.any():
            continue
        count = int(mask.sum())
        observed = float(labels[mask].mean())
        z_value = 1.959963984540054
        denominator = 1 + z_value**2 / count
        centre = (observed + z_value**2 / (2 * count)) / denominator
        margin = (
            z_value
            * np.sqrt(
                observed * (1 - observed) / count
                + z_value**2 / (4 * count**2)
            )
            / denominator
        )
        rows.append(
            {
                "bin": bin_index,
                "mean_probability": float(probabilities[mask].mean()),
                "observed_fraction": observed,
                "count": count,
                "observed_ci_low": float(max(0.0, centre - margin)),
                "observed_ci_high": float(min(1.0, centre + margin)),
            }
        )
    return pd.DataFrame(rows)


def calibration_slope_intercept(
    labels: np.ndarray,
    probabilities: np.ndarray,
    dates: pd.DatetimeIndex | None = None,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """Estimate calibration intercept and slope with year-clustered intervals.

    The calibration model regresses the binary outcome on the logit of the
    forecast probability.  When dates are supplied, the sandwich covariance
    treats calendar years as clusters; this avoids presenting daily samples as
    independent observations.
    """

    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(labels) != len(probabilities):
        raise ValueError("Calibration inputs must have equal lengths.")
    if np.unique(labels).size != 2:
        raise ValueError("Calibration diagnostics require both target classes.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2_000,
    )
    model.fit(logits.reshape(-1, 1), labels)
    intercept = float(model.intercept_[0])
    slope = float(model.coef_[0, 0])

    design = np.column_stack([np.ones(len(logits)), logits])
    fitted = model.predict_proba(logits.reshape(-1, 1))[:, 1]
    weights = np.clip(fitted * (1 - fitted), 1e-12, None)
    bread = np.linalg.pinv(design.T @ (weights[:, None] * design))
    if dates is None:
        score = design * (labels - fitted)[:, None]
        meat = score.T @ score
        cluster_count = len(labels)
        covariance_type = "heteroskedasticity_robust"
    else:
        dates = pd.DatetimeIndex(dates)
        if len(dates) != len(labels):
            raise ValueError("Calibration dates must match the target length.")
        years = np.asarray(dates.year)
        unique_years = np.unique(years)
        if len(unique_years) < 2:
            raise ValueError("At least two years are required for clustered intervals.")
        cluster_scores = np.asarray(
            [
                (
                    design[years == year]
                    * (labels[years == year] - fitted[years == year])[:, None]
                ).sum(axis=0)
                for year in unique_years
            ]
        )
        meat = cluster_scores.T @ cluster_scores
        cluster_count = len(unique_years)
        meat *= cluster_count / (cluster_count - 1)
        covariance_type = "calendar_year_clustered"
    covariance = bread @ meat @ bread
    standard_errors = np.sqrt(np.clip(np.diag(covariance), 0, None))
    z_value = NormalDist().inv_cdf(0.5 + confidence_level / 2)
    return {
        "calibration_intercept_test": intercept,
        "calibration_intercept_test_ci_low": float(intercept - z_value * standard_errors[0]),
        "calibration_intercept_test_ci_high": float(intercept + z_value * standard_errors[0]),
        "calibration_slope_test": slope,
        "calibration_slope_test_ci_low": float(slope - z_value * standard_errors[1]),
        "calibration_slope_test_ci_high": float(slope + z_value * standard_errors[1]),
        "calibration_interval_clusters": float(cluster_count),
        "calibration_interval_covariance": covariance_type,
    }


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    order = np.argsort(probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    positions = np.searchsorted(sorted_probabilities, candidates, side="left")
    positive_prefix = np.concatenate(([0], np.cumsum(sorted_labels)))
    true_positive = labels.sum() - positive_prefix[positions]
    predicted_positive = len(labels) - positions
    false_positive = predicted_positive - true_positive
    false_negative = labels.sum() - true_positive
    if metric == "f1":
        denominators = 2 * true_positive + false_positive + false_negative
        scores = np.divide(
            2 * true_positive,
            denominators,
            out=np.zeros_like(denominators, dtype=float),
            where=denominators > 0,
        )
    elif metric == "csi":
        denominators = true_positive + false_positive + false_negative
        scores = np.divide(
            true_positive,
            denominators,
            out=np.zeros_like(denominators, dtype=float),
            where=denominators > 0,
        )
    else:
        raise ValueError(f"Unsupported threshold metric: {metric}")
    best_score = float(scores.max())
    best_thresholds = candidates[np.isclose(scores, best_score)]
    return float(best_thresholds.max()), float(best_score)


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    reliability_bins: int = 10,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    has_both_classes = np.unique(labels).size == 2
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    specificity_denominator = true_negative + false_positive
    csi_denominator = true_positive + false_positive + false_negative
    warning_denominator = true_positive + false_positive
    roc_auc = (
        float(roc_auc_score(labels, probabilities))
        if np.unique(labels).size == 2
        else float("nan")
    )
    average_precision = (
        float(average_precision_score(labels, probabilities))
        if np.unique(labels).size == 2
        else float("nan")
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
            if has_both_classes
            else float("nan")
        ),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": (
            float(true_negative / specificity_denominator)
            if specificity_denominator
            else float("nan")
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "ece": expected_calibration_error(
            labels,
            probabilities,
            bins=reliability_bins,
        ),
        "mcc": (
            float(matthews_corrcoef(labels, predictions))
            if has_both_classes
            else float("nan")
        ),
        "critical_success_index": (
            float(true_positive / csi_denominator) if csi_denominator else 0.0
        ),
        "false_alarm_ratio": (
            float(false_positive / warning_denominator) if warning_denominator else 0.0
        ),
        "true_negative": float(true_negative),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_positive": float(true_positive),
        "threshold": float(threshold),
        "prevalence": float(labels.mean()),
    }


def _event_spans(
    positives: np.ndarray,
    dates: pd.DatetimeIndex,
    allowed_gap_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    positive_dates = dates[np.asarray(positives, dtype=bool)]
    if positive_dates.empty:
        return []
    spans = []
    start = positive_dates[0]
    previous = positive_dates[0]
    for date in positive_dates[1:]:
        if (date - previous).days > allowed_gap_days + 1:
            spans.append((start, previous))
            start = date
        previous = date
    spans.append((start, previous))
    return spans


def _event_diagnostics_core(
    labels: np.ndarray,
    predictions: np.ndarray,
    dates: pd.DatetimeIndex,
    allowed_gap_days: int = 1,
    issue_dates: pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """Compute event-level detection, pre-onset warning, and false-alarm span counts."""

    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=bool)
    dates = pd.DatetimeIndex(dates)
    if issue_dates is not None:
        issue_dates = pd.DatetimeIndex(issue_dates)
        if len(issue_dates) != len(dates):
            raise ValueError("Issue dates must match target dates length.")

    actual_events = _event_spans(labels, dates, allowed_gap_days)
    predicted_events = _event_spans(predictions, dates, allowed_gap_days)
    detected = 0
    pre_onset_detected = 0
    onset_errors: list[int] = []
    overall_leads: list[int] = []
    pre_onset_leads: list[int] = []
    for actual_start, actual_end in actual_events:
        matching_positions = np.flatnonzero(
            predictions & (dates >= actual_start) & (dates <= actual_end)
        )
        if len(matching_positions):
            detected += 1
            first_pos = int(matching_positions[0])
            onset_errors.append(int((dates[first_pos] - actual_start).days))
            if issue_dates is not None:
                lead_days = int((actual_start - issue_dates[first_pos]).days)
                overall_leads.append(lead_days)
                if issue_dates[first_pos] < actual_start:
                    pre_onset_detected += 1
                    pre_onset_leads.append(lead_days)

    false_alarm_events = 0
    fa_durations: list[int] = []
    fa_predicted_days = 0
    positive_mask = np.asarray(labels, dtype=bool)
    for predicted_start, predicted_end in predicted_events:
        span_mask = (dates >= predicted_start) & (dates <= predicted_end)
        if not positive_mask[span_mask].any():
            false_alarm_events += 1
            fa_durations.append(int((predicted_end - predicted_start).days + 1))
            fa_predicted_days += int(predictions[span_mask].sum())

    return {
        "actual_events": len(actual_events),
        "detected_events": detected,
        "pre_onset_detected_events": pre_onset_detected,
        "predicted_events": len(predicted_events),
        "false_alarm_events": false_alarm_events,
        "false_alarm_days": sum(fa_durations),
        "false_alarm_predicted_days": fa_predicted_days,
        "onset_errors": onset_errors,
        "overall_leads": overall_leads,
        "pre_onset_leads": pre_onset_leads,
        "fa_durations": fa_durations,
    }


def event_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    dates: pd.DatetimeIndex,
    allowed_gap_days: int = 1,
    issue_dates: pd.DatetimeIndex | None = None,
) -> dict[str, float]:
    predictions = np.asarray(probabilities) >= threshold
    core = _event_diagnostics_core(
        labels=labels,
        predictions=predictions,
        dates=dates,
        allowed_gap_days=allowed_gap_days,
        issue_dates=issue_dates,
    )
    actual = core["actual_events"]
    detected = core["detected_events"]
    pre_onset = core["pre_onset_detected_events"]
    predicted = core["predicted_events"]
    false_alarms = core["false_alarm_events"]
    fa_durations = core["fa_durations"]
    has_issue = issue_dates is not None
    return {
        "actual_events": float(actual),
        "detected_events": float(detected),
        "missed_events": float(actual - detected),
        "event_detection_rate": (
            detected / actual if actual else float("nan")
        ),
        "pre_onset_detected_events": float(pre_onset) if has_issue else float("nan"),
        "pre_onset_missed_events": (
            float(actual - pre_onset) if has_issue else float("nan")
        ),
        "pre_onset_event_detection_rate": (
            (pre_onset / actual if actual else float("nan"))
            if has_issue
            else float("nan")
        ),
        "predicted_events": float(predicted),
        "false_alarm_events": float(false_alarms),
        "event_false_alarm_ratio": (
            false_alarms / predicted if predicted else 0.0
        ),
        "false_alarm_days": float(core["false_alarm_days"]),
        "false_alarm_predicted_days": float(core["false_alarm_predicted_days"]),
        "false_alarm_mean_duration_days": (
            float(np.mean(fa_durations)) if fa_durations else float("nan")
        ),
        "false_alarm_max_duration_days": (
            float(np.max(fa_durations)) if fa_durations else 0.0
        ),
        "median_onset_delay_days": (
            float(np.median(core["onset_errors"]))
            if core["onset_errors"]
            else float("nan")
        ),
        "median_warning_lead_days": (
            float(np.median(core["overall_leads"]))
            if (has_issue and core["overall_leads"])
            else float("nan")
        ),
        "pre_onset_median_warning_lead_days": (
            float(np.median(core["pre_onset_leads"]))
            if (has_issue and core["pre_onset_leads"])
            else float("nan")
        ),
    }


def event_catalog(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    target_dates: pd.DatetimeIndex,
    issue_dates: pd.DatetimeIndex,
    target_values: np.ndarray,
    allowed_gap_days: int = 1,
) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    target_values = np.asarray(target_values, dtype=float)
    if not (
        len(labels)
        == len(probabilities)
        == len(target_dates)
        == len(issue_dates)
        == len(target_values)
    ):
        raise ValueError("Event-catalog inputs must have equal lengths.")

    predictions = probabilities >= threshold
    rows = []
    for event_number, (event_start, event_end) in enumerate(
        _event_spans(labels, target_dates, allowed_gap_days),
        start=1,
    ):
        event_mask = (target_dates >= event_start) & (target_dates <= event_end)
        event_positions = np.flatnonzero(event_mask)
        warning_positions = event_positions[predictions[event_positions]]
        peak_position = event_positions[
            int(np.nanargmax(target_values[event_positions]))
        ]
        detected = len(warning_positions) > 0
        first_position = int(warning_positions[0]) if detected else None
        first_target_date = (
            target_dates[first_position] if first_position is not None else pd.NaT
        )
        first_issue_date = (
            issue_dates[first_position] if first_position is not None else pd.NaT
        )
        warned_before_onset = bool(detected and (first_issue_date < event_start))
        rows.append(
            {
                "event_number": event_number,
                "event_start": event_start,
                "event_end": event_end,
                "duration_days": int((event_end - event_start).days + 1),
                "peak_date": target_dates[peak_position],
                "peak_target_value": float(target_values[peak_position]),
                "peak_probability": float(probabilities[peak_position]),
                "peak_detected": bool(predictions[peak_position]),
                "detected": detected,
                "warned_before_onset": warned_before_onset,
                "first_warning_target_date": first_target_date,
                "first_warning_issue_date": first_issue_date,
                "onset_delay_target_days": (
                    int((first_target_date - event_start).days) if detected else np.nan
                ),
                "warning_lead_to_onset_days": (
                    int((event_start - first_issue_date).days) if detected else np.nan
                ),
                "pre_onset_warning_lead_days": (
                    int((event_start - first_issue_date).days)
                    if warned_before_onset
                    else np.nan
                ),
                "warning_days_within_event": int(len(warning_positions)),
            }
        )
    return pd.DataFrame(rows)


def cost_loss_analysis(
    labels: np.ndarray,
    probabilities: np.ndarray,
    ratios: list[float],
) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    rows = []
    for ratio in ratios:
        if not 0 < ratio < 1:
            raise ValueError("Cost-loss ratios must be between zero and one.")
        decisions = probabilities >= ratio
        hits = int(np.sum(decisions & (labels == 1)))
        false_alarms = int(np.sum(decisions & (labels == 0)))
        misses = int(np.sum(~decisions & (labels == 1)))
        forecast_expense = ratio * (hits + false_alarms) + misses
        climatology_expense = min(ratio * len(labels), int(labels.sum()))
        perfect_expense = ratio * int(labels.sum())
        denominator = climatology_expense - perfect_expense
        relative_value = (
            (climatology_expense - forecast_expense) / denominator
            if denominator > 0
            else float("nan")
        )
        rows.append(
            {
                "cost_loss_ratio": float(ratio),
                "decision_threshold": float(ratio),
                "forecast_expense": float(forecast_expense),
                "climatology_expense": float(climatology_expense),
                "perfect_expense": float(perfect_expense),
                "relative_economic_value": float(relative_value),
            }
        )
    return pd.DataFrame(rows)


def _year_event_bootstrap_counts(
    labels: np.ndarray,
    predictions: np.ndarray,
    dates: pd.DatetimeIndex,
    years: np.ndarray,
    unique_years: np.ndarray,
    event_gap_days: int,
    issue_dates: pd.DatetimeIndex | None,
) -> dict[int, dict[str, int]]:
    per_year: dict[int, dict[str, int]] = {}
    for year in unique_years:
        year_mask = years == year
        core = _event_diagnostics_core(
            labels=labels[year_mask],
            predictions=predictions[year_mask],
            dates=dates[year_mask],
            allowed_gap_days=event_gap_days,
            issue_dates=issue_dates[year_mask] if issue_dates is not None else None,
        )
        per_year[int(year)] = {
            "actual_events": core["actual_events"],
            "detected_events": core["detected_events"],
            "pre_onset_detected_events": core["pre_onset_detected_events"],
            "predicted_events": core["predicted_events"],
            "false_alarm_events": core["false_alarm_events"],
            "false_alarm_days": core["false_alarm_days"],
        }
    return per_year


def _aggregate_sampled_event_metrics(
    sampled_years: np.ndarray,
    year_counts: dict[int, dict[str, int]],
    has_issue_dates: bool,
) -> dict[str, float]:
    actual = sum(year_counts[int(y)]["actual_events"] for y in sampled_years)
    detected = sum(year_counts[int(y)]["detected_events"] for y in sampled_years)
    pre_onset = sum(
        year_counts[int(y)]["pre_onset_detected_events"] for y in sampled_years
    )
    predicted = sum(year_counts[int(y)]["predicted_events"] for y in sampled_years)
    false_alarms = sum(
        year_counts[int(y)]["false_alarm_events"] for y in sampled_years
    )
    fa_days = sum(year_counts[int(y)]["false_alarm_days"] for y in sampled_years)
    result = {
        "event_detection_rate": (
            detected / actual if actual > 0 else float("nan")
        ),
        "event_false_alarm_ratio": (
            false_alarms / predicted if predicted > 0 else 0.0
        ),
        "false_alarm_days": float(fa_days),
    }
    if has_issue_dates:
        result["pre_onset_event_detection_rate"] = (
            pre_onset / actual if actual > 0 else float("nan")
        )
    return result


def block_bootstrap_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    dates: pd.DatetimeIndex,
    iterations: int,
    confidence_level: float,
    seed: int,
    reliability_bins: int,
    issue_dates: pd.DatetimeIndex | None = None,
    event_gap_days: int = 0,
) -> dict[str, float]:
    labels_arr = np.asarray(labels, dtype=int)
    probabilities_arr = np.asarray(probabilities, dtype=float)
    predictions_arr = probabilities_arr >= threshold
    dates_idx = pd.DatetimeIndex(dates)
    years = np.asarray(dates_idx.year)
    unique_years = np.unique(years)
    if len(unique_years) < 2:
        raise ValueError("At least two years are required for block bootstrap.")
    year_counts = _year_event_bootstrap_counts(
        labels=labels_arr,
        predictions=predictions_arr,
        dates=dates_idx,
        years=years,
        unique_years=unique_years,
        event_gap_days=event_gap_days,
        issue_dates=pd.DatetimeIndex(issue_dates)
        if issue_dates is not None
        else None,
    )
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {}
    metric_cache: dict[tuple[int, ...], dict[str, float]] = {}
    event_bearing_iterations = 0
    distinct_year_counts: list[int] = []
    for _ in range(iterations):
        sampled_years = rng.choice(
            unique_years,
            size=len(unique_years),
            replace=True,
        )
        distinct_year_counts.append(len(set(map(int, sampled_years))))
        cache_key = tuple(sorted(map(int, sampled_years)))
        if cache_key not in metric_cache:
            sample_indices = np.concatenate(
                [np.flatnonzero(years == year) for year in sampled_years]
            )
            cached_metrics = binary_metrics(
                labels_arr[sample_indices],
                probabilities_arr[sample_indices],
                threshold,
                reliability_bins,
            )
            cached_metrics.update(
                _aggregate_sampled_event_metrics(
                    sampled_years=sampled_years,
                    year_counts=year_counts,
                    has_issue_dates=issue_dates is not None,
                )
            )
            metric_cache[cache_key] = cached_metrics
        sample_metrics = metric_cache[cache_key]
        if np.isfinite(sample_metrics["event_detection_rate"]):
            event_bearing_iterations += 1
        for name, value in sample_metrics.items():
            if name in {
                "true_negative",
                "false_positive",
                "false_negative",
                "true_positive",
                "threshold",
            }:
                continue
            if np.isfinite(value):
                collected.setdefault(name, []).append(value)

    alpha = 1 - confidence_level
    intervals: dict[str, float] = {
        "bootstrap_iterations": float(iterations),
        "bootstrap_event_bearing_iterations": float(event_bearing_iterations),
        "bootstrap_mean_distinct_years": float(np.mean(distinct_year_counts)),
    }
    for name, values in collected.items():
        if not values:
            continue
        intervals[f"{name}_ci_low"] = float(np.quantile(values, alpha / 2))
        intervals[f"{name}_ci_high"] = float(np.quantile(values, 1 - alpha / 2))
    return intervals


def paired_block_bootstrap_difference(
    labels: np.ndarray,
    first_probabilities: np.ndarray,
    second_probabilities: np.ndarray,
    first_threshold: float,
    second_threshold: float,
    dates: pd.DatetimeIndex,
    metric: str,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    scorers: dict[str, Callable[[np.ndarray, np.ndarray, float], float]] = {
        "f1": lambda y, p, threshold: f1_score(
            y,
            p >= threshold,
            zero_division=0,
        ),
        "average_precision": lambda y, p, threshold: average_precision_score(y, p),
        "brier_score": lambda y, p, threshold: brier_score_loss(y, p),
    }
    if metric not in scorers:
        raise ValueError(f"Unsupported paired metric: {metric}")
    if not (
        len(labels)
        == len(first_probabilities)
        == len(second_probabilities)
        == len(dates)
    ):
        raise ValueError("Paired bootstrap inputs must have equal lengths.")
    scorer = scorers[metric]
    years = np.asarray(dates.year)
    unique_years = np.unique(years)
    if len(unique_years) < 2:
        raise ValueError("At least two years are required for paired bootstrap.")
    rng = np.random.default_rng(seed)
    differences = []
    difference_cache: dict[tuple[int, ...], float | None] = {}
    attempts = 0
    maximum_attempts = iterations * 50
    while len(differences) < iterations and attempts < maximum_attempts:
        attempts += 1
        sampled_years = rng.choice(
            unique_years,
            size=len(unique_years),
            replace=True,
        )
        cache_key = tuple(sorted(map(int, sampled_years)))
        if cache_key in difference_cache:
            cached = difference_cache[cache_key]
            if cached is not None:
                differences.append(cached)
            continue
        indices = np.concatenate(
            [np.flatnonzero(years == year) for year in sampled_years]
        )
        # Average precision and rare-event F1 comparisons are undefined or
        # uninformative
        # when a resample contains no positive event.  Record the number of
        # attempted draws rather than silently treating such draws as zero.
        if np.unique(labels[indices]).size < 2:
            difference_cache[cache_key] = None
            continue
        first = scorer(
            labels[indices],
            first_probabilities[indices],
            first_threshold,
        )
        second = scorer(
            labels[indices],
            second_probabilities[indices],
            second_threshold,
        )
        difference = float(first - second)
        difference_cache[cache_key] = difference
        differences.append(difference)

    if len(differences) < iterations:
        raise ValueError(
            "Could not draw enough two-class temporal bootstrap samples."
        )

    alpha = 1 - confidence_level
    lower = float(np.quantile(differences, alpha / 2))
    upper = float(np.quantile(differences, 1 - alpha / 2))
    return {
        "metric": metric,
        "mean_difference": float(np.mean(differences)),
        "ci_low": lower,
        "ci_high": upper,
        "probability_first_better": float(np.mean(np.asarray(differences) > 0)),
        "bootstrap_iterations_valid": int(len(differences)),
        "bootstrap_iterations_attempted": int(attempts),
    }
