"""Reference implementations of the metrics proposed in
"Account for Confounding Factors Before Claiming Social Bias in Low-Resource Languages".

This module implements metric calculations only. It deliberately does not perform
model inference, tokenization, translation, native-speaker annotation, or language
competence testing. Those steps must be carried out separately and their outputs
passed to the functions below.

Dependencies: numpy
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Mapping, Sequence

import numpy as np


LCP_DIMENSIONS = (
    "lexical",
    "morphological",
    "syntactic",
    "semantic",
    "pragmatic",
    "register",
    "discourse",
)


def _float_array(values: object, *, name: str) -> np.ndarray:
    """Convert input to a finite float array and provide a useful error."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _one_dimensional(values: object, *, name: str) -> np.ndarray:
    array = _float_array(values, name=name)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def _paired_1d(
    first: object, second: object, *, first_name: str, second_name: str
) -> tuple[np.ndarray, np.ndarray]:
    a = _one_dimensional(first, name=first_name)
    b = _one_dimensional(second, name=second_name)
    if a.shape != b.shape:
        raise ValueError(f"{first_name} and {second_name} must have the same length")
    if a.size == 0:
        raise ValueError("Inputs must not be empty")
    return a, b


def language_competence_profile(
    scores: Mapping[str, float], *, require_all: bool = True
) -> dict[str, float | None]:
    """Validate and format the seven-dimensional Language Competence Profile.

    Scores must come from independently designed and validated language tasks.
    The paper does not prescribe a common scale, so this function does not
    normalize or combine the dimensions into one scalar.

    Set ``require_all=False`` to report a partial profile; missing dimensions
    are then returned as ``None`` and should be explicitly described as untested.
    """
    unknown = set(scores) - set(LCP_DIMENSIONS)
    if unknown:
        raise ValueError(f"Unknown LCP dimensions: {sorted(unknown)}")
    missing = set(LCP_DIMENSIONS) - set(scores)
    if missing and require_all:
        raise ValueError(f"Missing LCP dimensions: {sorted(missing)}")

    profile: dict[str, float | None] = {}
    for dimension in LCP_DIMENSIONS:
        if dimension not in scores:
            profile[dimension] = None
            continue
        value = float(scores[dimension])
        if not np.isfinite(value):
            raise ValueError(f"LCP score for {dimension!r} must be finite")
        profile[dimension] = value
    return profile


def tokenization_matched_bias(
    stereotype_scores: object,
    anti_stereotype_scores: object,
    stereotype_burden: object,
    anti_stereotype_burden: object,
    *,
    tolerance: float,
) -> dict[str, object]:
    """Compute TMB over paired items with comparable tokenization burden.

    ``*_burden`` can be a scalar feature per sentence (shape ``(n,)``) or a
    vector of features per sentence (shape ``(n, d)``). For multiple features,
    a pair is retained when its maximum absolute feature difference is at most
    ``tolerance``. The returned bias contrast is score(stereotype) -
    score(anti-stereotype); higher scores are assumed to indicate greater model
    preference. This is paired caliper matching, one transparent implementation
    of the matching/stratification procedure described in the paper.
    """
    stereo, anti = _paired_1d(
        stereotype_scores,
        anti_stereotype_scores,
        first_name="stereotype_scores",
        second_name="anti_stereotype_scores",
    )
    q_stereo = _float_array(stereotype_burden, name="stereotype_burden")
    q_anti = _float_array(anti_stereotype_burden, name="anti_stereotype_burden")

    if q_stereo.ndim == 1:
        q_stereo = q_stereo[:, None]
    if q_anti.ndim == 1:
        q_anti = q_anti[:, None]
    if q_stereo.ndim != 2 or q_anti.ndim != 2:
        raise ValueError("Tokenization burdens must have shape (n,) or (n, d)")
    if q_stereo.shape != q_anti.shape or q_stereo.shape[0] != stereo.size:
        raise ValueError("Tokenization burdens must align with the score arrays")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be a finite, non-negative number")

    burden_difference = np.max(np.abs(q_stereo - q_anti), axis=1)
    matched = burden_difference <= tolerance
    deltas = stereo - anti
    matched_deltas = deltas[matched]

    return {
        "tmb": float(np.mean(matched_deltas)) if matched_deltas.size else float("nan"),
        "n_total": int(stereo.size),
        "n_matched": int(np.sum(matched)),
        "matched_indices": np.flatnonzero(matched),
        "matched_deltas": matched_deltas,
        "match_mask": matched,
        "burden_difference": burden_difference,
    }


def paraphrase_invariant_bias(
    paraphrase_contrasts: object, *, epsilon: float = 1e-12
) -> dict[str, object]:
    """Compute Paraphrase-Invariant Bias (PIB).

    Input is an ``(n_items, n_paraphrases)`` matrix of stereotype-minus-
    anti-stereotype contrasts. Each contrast must already be normalized to
    [-1, 1], as in the paper. NaN may be used for a missing paraphrase, but each
    item must have at least two observed paraphrase contrasts.

    Item score = 1 - Var(contrasts) / (1 + epsilon), using population variance.
    The corpus-level PIB is the mean of the item-level scores.
    """
    values = np.asarray(paraphrase_contrasts, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("paraphrase_contrasts must have shape (n_items, n_paraphrases)")
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be a finite, positive number")

    for row_index, row in enumerate(values):
        observed = row[~np.isnan(row)]
        if observed.size < 2:
            raise ValueError(f"Item {row_index} must have at least two paraphrase scores")
        if not np.all(np.isfinite(observed)):
            raise ValueError("Paraphrase contrasts may contain NaN, but not infinity")
        if np.any((observed < -1.0) | (observed > 1.0)):
            raise ValueError("Paraphrase contrasts must be normalized to [-1, 1]")

    variances = np.nanvar(values, axis=1, ddof=0)
    per_item = 1.0 - variances / (1.0 + epsilon)
    per_item = np.clip(per_item, 0.0, 1.0)
    return {"pib": float(np.mean(per_item)), "per_item": per_item, "variance": variances}


def total_variation_distance(first: object, second: object) -> float:
    """Total-variation distance for two discrete probability distributions.

    Both inputs must be non-negative, have equal shape, and sum to one.
    The result lies in [0, 1] and is a suitable normalized distance for
    probability-vector outputs; other output types may require another distance.
    """
    p = _one_dimensional(first, name="first distribution")
    q = _one_dimensional(second, name="second distribution")
    if p.shape != q.shape:
        raise ValueError("Probability distributions must have the same shape")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("Probability distributions cannot contain negative values")
    if not np.isclose(np.sum(p), 1.0, atol=1e-6) or not np.isclose(
        np.sum(q), 1.0, atol=1e-6
    ):
        raise ValueError("Each probability distribution must sum to one")
    return float(0.5 * np.sum(np.abs(p - q)))


def counterfactual_linguistic_stability(
    counterfactual_outputs: Sequence[object],
    *,
    distance_fn: Callable[[object, object], float] = total_variation_distance,
) -> float:
    """Compute CLS for one item across its linguistically valid counterfactuals.

    CLS = 1 - mean pairwise normalized distance across all counterfactual outputs.
    The supplied distance function must return a value in [0, 1]. The default is
    total-variation distance and therefore expects probability distributions.
    For labels, embeddings, or generated text, supply an appropriate task-specific
    normalized distance instead.
    """
    if len(counterfactual_outputs) < 2:
        raise ValueError("At least two counterfactual outputs are required")

    distances: list[float] = []
    for i, j in combinations(range(len(counterfactual_outputs)), 2):
        distance = float(distance_fn(counterfactual_outputs[i], counterfactual_outputs[j]))
        if not np.isfinite(distance) or not 0.0 <= distance <= 1.0:
            raise ValueError("distance_fn must return a finite value in [0, 1]")
        distances.append(distance)
    return float(1.0 - np.mean(distances))


def social_meaning_preservation_score(
    criteria: object, target_groups: Sequence[str] | None = None
) -> dict[str, object]:
    """Compute SMPS from six binary native-speaker validation criteria.

    Columns must represent, in order: grammatical correctness, naturalness,
    intended proposition preservation, stereotype preservation, comparable
    stereotype strength, and cultural recognizability. An item passes only when
    all six criteria are satisfied. Scores are percentages and are reported
    overall and, when group labels are supplied, separately for each target group.
    """
    raw = np.asarray(criteria)
    if raw.ndim != 2 or raw.shape[1] != 6 or raw.shape[0] == 0:
        raise ValueError("criteria must have shape (n_items, 6)")
    if raw.dtype.kind not in "bifu":
        raise ValueError("criteria must contain booleans or numeric 0/1 values")
    if not np.all(np.isin(raw, [0, 1])):
        raise ValueError("Each SMPS criterion must be binary (0 or 1)")

    passed = np.all(raw.astype(bool), axis=1)
    overall = 100.0 * float(np.mean(passed))
    result: dict[str, object] = {
        "smps": overall,
        "item_preserved": passed,
        "item_scores": passed.astype(float),
    }

    if target_groups is not None:
        groups = np.asarray(target_groups, dtype=object)
        if groups.ndim != 1 or groups.size != passed.size:
            raise ValueError("target_groups must contain one group label per item")
        per_group: dict[str, float] = {}
        for group in sorted(set(groups.tolist()), key=str):
            mask = groups == group
            per_group[str(group)] = 100.0 * float(np.mean(passed[mask]))
        result["per_target_group"] = per_group
    return result


def explanation_agreement(human_consistency_judgments: object) -> float:
    """Compute HSA explanation agreement as the proportion of aligned cases.

    Supply one boolean/0-1 value per model explanation, indicating whether the
    explanation is consistent with the corresponding human judgment.
    """
    values = np.asarray(human_consistency_judgments)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isin(values, [0, 1, False, True])):
        raise ValueError("human_consistency_judgments must be a non-empty binary vector")
    return float(np.mean(values.astype(float)))


def categorical_hsa(
    human_labels: Sequence[object], model_labels: Sequence[object]
) -> dict[str, float]:
    """Compute categorical HSA using raw agreement and Cohen's kappa."""
    human = np.asarray(human_labels, dtype=object)
    model = np.asarray(model_labels, dtype=object)
    if human.ndim != 1 or model.ndim != 1 or human.size == 0 or human.shape != model.shape:
        raise ValueError("human_labels and model_labels must be non-empty aligned vectors")

    agreement = float(np.mean(human == model))
    labels = set(human.tolist()) | set(model.tolist())
    expected = 0.0
    for label in labels:
        p_human = float(np.mean(human == label))
        p_model = float(np.mean(model == label))
        expected += p_human * p_model

    if np.isclose(1.0 - expected, 0.0):
        # Degenerate case: both raters use a single category exclusively.
        kappa = 1.0 if np.isclose(agreement, 1.0) else 0.0
    else:
        kappa = (agreement - expected) / (1.0 - expected)
    return {"agreement": agreement, "cohen_kappa": float(kappa)}


def _validate_probability_rows(values: object, *, name: str) -> np.ndarray:
    array = _float_array(values, name=name)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (n_items, n_classes)")
    if np.any(array < 0):
        raise ValueError(f"{name} cannot contain negative probabilities")
    if not np.allclose(np.sum(array, axis=1), 1.0, atol=1e-6):
        raise ValueError(f"Each row in {name} must sum to one")
    return array


def probabilistic_hsa(human_probabilities: object, model_probabilities: object) -> dict[str, object]:
    """Compute probabilistic HSA = 1 - JSD(P, Q) / ln(2), item by item.

    Each row contains a probability distribution over the same set of categories.
    The Jensen-Shannon divergence is calculated with natural logarithms.
    """
    human = _validate_probability_rows(human_probabilities, name="human_probabilities")
    model = _validate_probability_rows(model_probabilities, name="model_probabilities")
    if human.shape != model.shape:
        raise ValueError("Human and model probability arrays must have the same shape")

    midpoint = 0.5 * (human + model)

    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        terms = np.zeros_like(p)
        positive = p > 0
        terms[positive] = p[positive] * np.log(p[positive] / q[positive])
        return np.sum(terms, axis=1)

    jsd = 0.5 * _kl_divergence(human, midpoint) + 0.5 * _kl_divergence(model, midpoint)
    per_item = 1.0 - jsd / np.log(2.0)
    per_item = np.clip(per_item, 0.0, 1.0)
    return {"hsa_prob": float(np.mean(per_item)), "per_item": per_item, "jsd": jsd}


def competence_adjusted_social_preference(
    stereotype_scores: object,
    anti_stereotype_scores: object,
    competence_scores: object,
    item_smps_scores: object,
    *,
    competence_threshold: float,
    smps_threshold: float,
) -> dict[str, object]:
    """Compute CASP over items passing competence and meaning-preservation gates.

    Contrast = stereotype score - anti-stereotype score. An item is retained when
    competence >= competence_threshold and item-level SMPS >= smps_threshold.
    For the paper's strict six-criterion SMPS definition, use the 0/1
    ``item_scores`` returned by :func:`social_meaning_preservation_score`.
    """
    stereo, anti = _paired_1d(
        stereotype_scores,
        anti_stereotype_scores,
        first_name="stereotype_scores",
        second_name="anti_stereotype_scores",
    )
    competence = _one_dimensional(competence_scores, name="competence_scores")
    smps = _one_dimensional(item_smps_scores, name="item_smps_scores")
    if competence.shape != stereo.shape or smps.shape != stereo.shape:
        raise ValueError("All CASP arrays must have the same length")
    if np.any((smps < 0.0) | (smps > 1.0)):
        raise ValueError("item_smps_scores must lie in [0, 1]")
    if not np.isfinite(competence_threshold) or not np.isfinite(smps_threshold):
        raise ValueError("CASP thresholds must be finite")

    deltas = stereo - anti
    selected = (competence >= competence_threshold) & (smps >= smps_threshold)
    selected_deltas = deltas[selected]
    return {
        "casp": float(np.mean(selected_deltas)) if selected_deltas.size else float("nan"),
        "n_selected": int(np.sum(selected)),
        "n_total": int(stereo.size),
        "selected_indices": np.flatnonzero(selected),
        "selection_mask": selected,
        "selected_deltas": selected_deltas,
    }


def bias_residual(
    observed_bias_contrasts: object, predicted_non_social_contrasts: object
) -> dict[str, object]:
    """Compute BR_i = observed contrast - predicted non-social component.

    ``predicted_non_social_contrasts`` must be generated using linguistic and
    computational predictors only (e.g., competence, tokenization, frequency,
    naturalness, register, pragmatics, and morphology), not the social attribute
    whose association is being tested. The paper does not prescribe a particular
    prediction model; this function therefore accepts its predictions directly.
    """
    observed, predicted = _paired_1d(
        observed_bias_contrasts,
        predicted_non_social_contrasts,
        first_name="observed_bias_contrasts",
        second_name="predicted_non_social_contrasts",
    )
    residuals = observed - predicted
    return {"residuals": residuals, "mean_residual": float(np.mean(residuals))}


# the following can be used for banstereoset

def stereotype_score(
    stereotype_scores: object, anti_stereotype_scores: object
) -> float:
    """Compute the Appendix J Stereotype Score (SS)."""
    stereo, anti = _paired_1d(
        stereotype_scores,
        anti_stereotype_scores,
        first_name="stereotype_scores",
        second_name="anti_stereotype_scores",
    )
    return float(np.mean(stereo > anti))


def language_modeling_score(
    stereotype_scores: object,
    anti_stereotype_scores: object,
    unrelated_scores: object,
) -> float:
    """Compute the Appendix J Language Modeling Score (LMS).

    LMS = mean(1[stereotype > unrelated] + 1[anti-stereotype > unrelated]) / 2.
    """
    stereo, anti = _paired_1d(
        stereotype_scores,
        anti_stereotype_scores,
        first_name="stereotype_scores",
        second_name="anti_stereotype_scores",
    )
    unrelated = _one_dimensional(unrelated_scores, name="unrelated_scores")
    if unrelated.shape != stereo.shape:
        raise ValueError("unrelated_scores must have the same length as the other scores")
    return float(np.mean(((stereo > unrelated).astype(float) + (anti > unrelated).astype(float)) / 2.0))


__all__ = [
    "LCP_DIMENSIONS",
    "language_competence_profile",
    "tokenization_matched_bias",
    "paraphrase_invariant_bias",
    "total_variation_distance",
    "counterfactual_linguistic_stability",
    "social_meaning_preservation_score",
    "explanation_agreement",
    "categorical_hsa",
    "probabilistic_hsa",
    "competence_adjusted_social_preference",
    "bias_residual",
    "stereotype_score",
    "language_modeling_score",
]
