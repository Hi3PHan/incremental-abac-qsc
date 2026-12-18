"""Data-driven weighting utilities shared by incremental ranking stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log
from typing import Sequence
import warnings

import numpy as np


def min_max_normalize(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Normalize each column to [0, 1], using 0.5 for constant columns."""
    rows = [list(map(float, row)) for row in matrix]
    if not rows:
        return []
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("weighting matrix must be rectangular")
    columns = list(zip(*rows))
    bounds = [(min(column), max(column)) for column in columns]
    return [
        [
            0.5 if high == low else (value - low) / (high - low)
            for value, (low, high) in zip(row, bounds)
        ]
        for row in rows
    ]


def normalization_bounds(
    matrix: Sequence[Sequence[float]],
) -> list[tuple[float, float]]:
    rows = [list(map(float, row)) for row in matrix]
    return [(min(column), max(column)) for column in zip(*rows)] if rows else []


def normalize_with_bounds(
    matrix: Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]],
) -> list[list[float]]:
    """Normalize using frozen bounds and clip later observations to [0, 1]."""
    result: list[list[float]] = []
    for row in matrix:
        normalized_row = []
        for value, (low, high) in zip(row, bounds):
            if high == low:
                normalized_row.append(0.5)
            else:
                scaled = (float(value) - low) / (high - low)
                normalized_row.append(min(1.0, max(0.0, scaled)))
        result.append(normalized_row)
    return result


def entropy_weight_details(
    normalized: Sequence[Sequence[float]],
    subjective_weights: Sequence[float] | None = None,
    lam: float = 1.0,
) -> tuple[list[float], list[float], list[float]]:
    """Return combined weights, per-column entropy and objective weights."""
    rows = [list(map(float, row)) for row in normalized]
    if not rows:
        return [], [], []
    width = len(rows[0])
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    if subjective_weights is None:
        subjective = [1.0 / width] * width
    else:
        subjective = list(map(float, subjective_weights))
        if len(subjective) != width or sum(subjective) <= 0:
            raise ValueError("subjective weights must match the matrix width")
        total = sum(subjective)
        subjective = [weight / total for weight in subjective]

    n = len(rows)
    entropies: list[float] = []
    for column in zip(*rows):
        total = sum(column)
        probabilities = (
            [value / total for value in column]
            if total > 0 else [1.0 / n] * n
        )
        if n <= 1:
            entropy = 1.0
        else:
            entropy = -sum(
                probability * log(probability)
                for probability in probabilities if probability > 0
            ) / log(n)
        entropies.append(min(1.0, max(0.0, entropy)))

    divergences = [1.0 - entropy for entropy in entropies]
    divergence_total = sum(divergences)
    objective = (
        [value / divergence_total for value in divergences]
        if divergence_total > 1e-12 else [1.0 / width] * width
    )
    combined = [
        lam * objective_weight + (1.0 - lam) * subjective_weight
        for objective_weight, subjective_weight in zip(objective, subjective)
    ]
    return combined, entropies, objective


def weighted_scores(
    matrix: Sequence[Sequence[float]],
    subjective_weights: Sequence[float] | None = None,
    lam: float = 1.0,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Normalize a raw matrix and calculate entropy-weighted row scores."""
    normalized = min_max_normalize(matrix)
    weights, entropies, objective = entropy_weight_details(
        normalized, subjective_weights, lam
    )
    scores = [
        sum(weight * value for weight, value in zip(weights, row))
        for row in normalized
    ]
    return scores, weights, entropies, objective


class AHPConsistencyError(ValueError):
    """Raised when an AHP matrix exceeds the configured CR limit."""


_RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}


def _as_matrix(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("weighting matrix must be two-dimensional")
    if values.shape[1] == 0:
        raise ValueError("weighting matrix must contain at least one criterion")
    if not np.isfinite(values).all():
        raise ValueError("weighting matrix must contain only finite values")
    return values


def _normalize_array(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    criterion_types: Sequence[str] | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    values = _as_matrix(matrix)
    directions = tuple(criterion_types or ("benefit",) * values.shape[1])
    if len(directions) != values.shape[1]:
        raise ValueError("criterion_types must match the matrix width")
    if any(value not in {"benefit", "cost"} for value in directions):
        raise ValueError("criterion types must be benefit or cost")
    resolved = (
        [
            (float(values[:, i].min()), float(values[:, i].max()))
            for i in range(values.shape[1])
        ]
        if bounds is None
        else [(float(low), float(high)) for low, high in bounds]
    )
    if len(resolved) != values.shape[1]:
        raise ValueError("normalization bounds must match the matrix width")
    normalized = np.empty_like(values, dtype=float)
    for i, ((low, high), direction) in enumerate(zip(resolved, directions)):
        if high == low:
            normalized[:, i] = 0.5
            continue
        scaled = np.clip((values[:, i] - low) / (high - low), 0.0, 1.0)
        normalized[:, i] = 1.0 - scaled if direction == "cost" else scaled
    return normalized, resolved


def compute_ewm_weights(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    criterion_types: Sequence[str] | None = None,
) -> np.ndarray:
    """Compute entropy-weight-method weights."""
    values = _as_matrix(matrix)
    width = values.shape[1]
    if values.shape[0] == 0:
        raise ValueError("EWM requires at least one observation")
    normalized, _ = _normalize_array(values, criterion_types)
    n = normalized.shape[0]
    if n <= 1:
        return np.full(width, 1.0 / width)
    totals = normalized.sum(axis=0)
    probabilities = np.divide(
        normalized,
        totals,
        out=np.full_like(normalized, 1.0 / n),
        where=totals > 0,
    )
    safe = np.where(probabilities > 0, probabilities, 1.0)
    entropy = -(probabilities * np.log(safe)).sum(axis=0) / np.log(n)
    divergence = np.clip(1.0 - entropy, 0.0, None)
    total = float(divergence.sum())
    return divergence / total if total > 1e-12 else np.full(width, 1.0 / width)


def compute_critic_weights(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    criterion_types: Sequence[str] | None = None,
) -> np.ndarray:
    """Compute CRITIC objective weights."""
    values = _as_matrix(matrix)
    width = values.shape[1]
    if values.shape[0] == 0:
        raise ValueError("CRITIC requires at least one observation")
    normalized, _ = _normalize_array(values, criterion_types)
    if normalized.shape[0] <= 1:
        return np.full(width, 1.0 / width)
    standard_deviation = normalized.std(axis=0, ddof=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(normalized, rowvar=False)
    if width == 1:
        correlation = np.ones((1, 1))
    correlation = np.nan_to_num(
        correlation, nan=1.0, posinf=1.0, neginf=-1.0
    )
    information = standard_deviation * np.sum(1.0 - correlation, axis=1)
    total = float(information.sum())
    return information / total if total > 1e-12 else np.full(width, 1.0 / width)


def compute_ahp_weights(
    pairwise_matrix: Sequence[Sequence[float]] | np.ndarray,
    consistency_threshold: float = 0.1,
    on_inconsistent: str = "raise",
) -> tuple[np.ndarray, float]:
    """Compute principal-eigenvector AHP weights and consistency ratio."""
    matrix = _as_matrix(pairwise_matrix)
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError("AHP pairwise matrix must be square")
    if rows > max(_RANDOM_INDEX):
        raise ValueError("AHP random index is only defined up to 15 criteria")
    if (matrix <= 0).any():
        raise ValueError("AHP pairwise values must be positive")
    if not np.allclose(np.diag(matrix), 1.0, atol=1e-8):
        raise ValueError("AHP pairwise matrix diagonal must equal 1")
    if not np.allclose(matrix * matrix.T, 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("AHP pairwise matrix must be reciprocal")
    if on_inconsistent not in {"raise", "warn", "ignore"}:
        raise ValueError("on_inconsistent must be raise, warn or ignore")
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    principal_index = int(np.argmax(eigenvalues.real))
    principal_value = float(eigenvalues[principal_index].real)
    vector = np.abs(eigenvectors[:, principal_index].real)
    weights = vector / vector.sum()
    consistency_index = (
        max(0.0, (principal_value - rows) / (rows - 1))
        if rows > 1 else 0.0
    )
    random_index = _RANDOM_INDEX[rows]
    ratio = consistency_index / random_index if random_index else 0.0
    if ratio >= consistency_threshold:
        message = (
            f"AHP consistency ratio {ratio:.6f} is not below "
            f"{consistency_threshold:.6f}"
        )
        if on_inconsistent == "raise":
            raise AHPConsistencyError(message)
        if on_inconsistent == "warn":
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return weights, ratio


def combine_weights(
    objective_weights: Sequence[float] | np.ndarray,
    ahp_weights: Sequence[float] | np.ndarray,
    lam: float = 0.5,
) -> np.ndarray:
    """Convexly combine objective and AHP weights."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    objective = np.asarray(objective_weights, dtype=float)
    subjective = np.asarray(ahp_weights, dtype=float)
    if (
        objective.ndim != 1
        or subjective.ndim != 1
        or objective.shape != subjective.shape
    ):
        raise ValueError("weight vectors must have equal one-dimensional shapes")
    if (objective < 0).any() or (subjective < 0).any():
        raise ValueError("weights must be non-negative")
    if objective.sum() <= 0 or subjective.sum() <= 0:
        raise ValueError("weight vectors must have positive sums")
    objective = objective / objective.sum()
    subjective = subjective / subjective.sum()
    result = lam * objective + (1.0 - lam) * subjective
    return result / result.sum()


@dataclass
class WeightCalibrator:
    """Stateful calibration for one ranking stage."""

    mode: str
    pairwise_matrix: Sequence[Sequence[float]]
    lam: float = 0.5
    criterion_types: Sequence[str] | None = None
    warmup_batches: int = 1
    recalibration_interval: int = 0
    consistency_threshold: float = 0.1
    on_inconsistent: str = "raise"
    weights: np.ndarray | None = field(default=None, init=False, repr=False)
    bounds: list[tuple[float, float]] | None = field(default=None, init=False)
    last_calibrated_batch: int | None = field(default=None, init=False)
    consistency_ratio: float | None = field(default=None, init=False)
    history: list[dict] = field(default_factory=list, init=False)
    _last_objective: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_ahp: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.mode = {"entropy": "ewm", "hybrid": "ewm_ahp"}.get(
            self.mode, self.mode
        )
        if self.mode not in {"ewm", "ahp", "ewm_ahp", "critic_ahp"}:
            raise ValueError(f"unknown weighting mode: {self.mode}")
        if self.warmup_batches < 1 or self.recalibration_interval < 0:
            raise ValueError("invalid warmup or recalibration interval")

    def should_recalibrate(
        self, batch_idx: int, concept_drift: bool = False
    ) -> bool:
        if self.weights is None or concept_drift:
            return True
        return bool(
            self.recalibration_interval > 0
            and self.last_calibrated_batch is not None
            and batch_idx - self.last_calibrated_batch
            >= self.recalibration_interval
        )

    def _calculate(
        self, matrix: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ahp, ratio = compute_ahp_weights(
            self.pairwise_matrix,
            self.consistency_threshold,
            self.on_inconsistent,
        )
        self.consistency_ratio = ratio
        if len(ahp) != matrix.shape[1]:
            raise ValueError("AHP criteria count does not match observations")
        objective = (
            compute_critic_weights(matrix, self.criterion_types)
            if self.mode == "critic_ahp"
            else compute_ewm_weights(matrix, self.criterion_types)
        )
        if self.mode == "ewm":
            combined = objective
        elif self.mode == "ahp":
            combined = ahp
        else:
            combined = combine_weights(objective, ahp, self.lam)
        return combined, objective, ahp

    def score(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        batch_idx: int,
        concept_drift: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        values = _as_matrix(matrix)
        if values.shape[0] == 0:
            return np.array([], dtype=float), np.array([], dtype=float), {}
        warm = batch_idx + 1 >= self.warmup_batches
        recalibrate = warm and self.should_recalibrate(batch_idx, concept_drift)
        if self.weights is None or recalibrate:
            calculated, objective, ahp = self._calculate(values)
            self._last_objective, self._last_ahp = objective, ahp
        else:
            calculated = self.weights
            objective, ahp = self._last_objective, self._last_ahp
        if recalibrate:
            self.weights = calculated.copy()
            _, self.bounds = _normalize_array(values, self.criterion_types)
            self.last_calibrated_batch = batch_idx
        active_weights = self.weights if self.weights is not None else calculated
        active_bounds = self.bounds if self.weights is not None else None
        normalized, current_bounds = _normalize_array(
            values, self.criterion_types, active_bounds
        )
        scores = normalized @ active_weights
        details = {
            "batch_id": batch_idx,
            "mode": self.mode,
            "weights": active_weights.tolist(),
            "objective_weights": objective.tolist(),
            "ahp_weights": ahp.tolist(),
            "consistency_ratio": self.consistency_ratio,
            "frozen": self.weights is not None,
            "recalibrated": recalibrate,
            "concept_drift": concept_drift,
            "normalization_bounds": self.bounds or current_bounds,
            "normalized_values": normalized.tolist(),
            "contributions": (normalized * active_weights).tolist(),
        }
        self.history.append({
            key: value
            for key, value in details.items()
            if key not in {"normalized_values", "contributions"}
        })
        return scores, active_weights.copy(), details
