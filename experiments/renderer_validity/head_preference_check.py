"""Check whether map scores distinguish selective concept preference flips.

Use cached FunnyBirds render logits, windows and maps. Match by part and
own-image peak hit so the check measures discrimination beyond that hit.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from renderer_statistics import METHODS, MODELS, PARTS, estimate, scores_from_peaks


def selective_flips(data):
    """Compare the same concept pair before and after each of five deletions."""
    query, foil = data["queries"], data["alternatives"]
    before = data["logits"].astype(float)
    after = data["deleted_logits"].astype(float)
    before_gap = np.take_along_axis(before, query[None], -1) - np.take_along_axis(
        before, foil[None], -1
    )
    after_gap = np.take_along_axis(after, query[None, :, None, :], -1) - (
        np.take_along_axis(after, foil[None, :, None, :], -1)
    )
    target_gap = np.diagonal(after_gap, axis1=2, axis2=3)
    other_gaps = np.where(np.eye(len(PARTS), dtype=bool), np.inf, after_gap)
    eligible = (before_gap > 0) & data["visible"][None]
    events = (target_gap < 0) & (other_gaps > 0).all(axis=2)
    return eligible, events


def stratified_auc(scores, events, groups, weights):
    """Pool positive/negative pairs within strata with half credit for ties."""
    wins, pairs = np.zeros(len(weights)), np.zeros(len(weights))
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if not events[indices].any() or events[indices].all():
            continue
        ordered = indices[np.argsort(scores[indices], kind="stable")]
        boundaries = np.r_[0, np.flatnonzero(np.diff(scores[ordered])) + 1]
        positive = np.add.reduceat(weights[:, ordered] * events[ordered], boundaries, axis=1)
        negative = np.add.reduceat(weights[:, ordered] * ~events[ordered], boundaries, axis=1)
        wins += (positive * (negative.cumsum(axis=1) - negative / 2)).sum(axis=1)
        pairs += positive.sum(axis=1) * negative.sum(axis=1)
    return np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)


def analyze(data):
    eligible, events = selective_flips(data)
    cohorts = {}
    for cohort in ("original200", "complement300"):
        rows = data[f"{cohort}_rows"]
        donors = data[f"{cohort}_donors"]
        scores = scores_from_peaks(data, rows, donors)
        weights = np.vstack([np.ones(len(rows)), data[f"{cohort}_weights"]])
        records = {}
        for model_index, model in enumerate(MODELS):
            image, part = np.where(eligible[model_index, rows])
            outcome = events[model_index, rows[image], part]
            records[model] = {
                "eligible_queries": len(outcome),
                "selective_flips": int(outcome.sum()),
                "parts": {
                    name: {"eligible": int((part == index).sum()),
                           "selective_flips": int(outcome[part == index].sum())}
                    for index, name in enumerate(PARTS)
                },
                "methods": {},
            }
            for method_index, method in enumerate(METHODS):
                hit, gain, excess = scores[model_index, method_index][:, image, part]
                groups = 2 * part + hit.astype(int)
                auc_g = stratified_auc(gain, outcome, groups, weights[:, image])
                auc_delta = stratified_auc(excess, outcome, groups, weights[:, image])
                difference = auc_delta - auc_g
                records[model]["methods"][method] = {
                    "hit": int(hit.sum()),
                    "selective_flips_among_hits": int(outcome[hit.astype(bool)].sum()),
                    "auc_G": estimate(auc_g[0], auc_g[1:]),
                    "auc_deltaG": estimate(auc_delta[0], auc_delta[1:]),
                    "auc_deltaG_minus_G": estimate(difference[0], difference[1:]),
                }
        cohorts[cohort] = records
    return {
        "scope": "Exploratory on both existing FunnyBirds cohorts and frozen checkpoints.",
        "eligibility": "The queried part is visible and outranks the fixed within-part foil on the original render.",
        "event": "Deleting the queried part reverses this preference. Every single deletion of a different part preserves it.",
        "statistic": "AUC over event/non-event pairs matched by part and own-image hit. Compare G and deltaG on the same pairs. The pointwise image bootstrap holds heads and donors fixed.",
        "cohorts": cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Frozen renderer-validity inputs.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as data:
        report = analyze(data)
    report["inputs_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
