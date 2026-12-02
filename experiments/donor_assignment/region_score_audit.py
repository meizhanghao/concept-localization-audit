"""Numerical comparison of two CUB localization scores under shared donor policies."""

from fractions import Fraction

import numpy as np

from .donor_assignment import sign_radius
from .donor_calibrated import solve_stratum, verify_mixture
from .donor_query_calibration import exact_species_block, group_mean_donor_totals

SCALE = 10_000


def hits(peaks, points):
    """CUB's inclusive keypoint test in a clipped h=45 peak window."""
    lower = np.maximum(peaks[..., None, :] - 45, 0)
    upper = np.minimum(peaks[..., None, :] + 45, 224)
    return ((points >= lower) & (points <= upper)).all(-1).any(-1)


def ci(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def top_k_records(importance, image, k):
    keep = np.zeros(len(image), bool)
    for value in np.unique(image):
        block = np.flatnonzero(image == value)
        order = np.argsort(-importance[block], kind="stable")[:k]
        keep[block[order]] = True
    return keep


def cap(cost, label_hits):
    lower = solve_stratum(-cost, label_hits)
    upper = solve_stratum(cost, label_hits)
    verify_mixture(lower, -cost, label_hits)
    verify_mixture(upper, cost, label_hits)
    return -lower["mean"], upper["mean"]


def equal_image(values, image, selected):
    size = int(image.max()) + 1
    n = np.bincount(image[selected], minlength=size)
    result = np.bincount(image[selected], weights=values[selected], minlength=size)
    assert (n > 0).all()
    return result / n


def schedule_bootstrap(own, donor, image, selected):
    """Image- and head-resampled estimates for a fixed historical schedule family."""
    weights = np.random.default_rng(2026120202).multinomial(
        image.max() + 1, np.full(image.max() + 1, 1 / (image.max() + 1)), size=3000)
    head_ids = np.random.default_rng(2026120203).integers(0, 5, size=(len(weights), 5))
    g_img = np.stack([equal_image(x, image, selected) for x in own - donor])
    own_img = np.stack([equal_image(x, image, selected) for x in own])
    g = (weights @ g_img.T) / weights.shape[1]
    score = g[:, 0] - g[np.arange(len(g))[:, None], head_ids + 1].mean(1)
    h = (weights @ own_img.T) / weights.shape[1]
    hg = h[:, 0] - h[np.arange(len(h))[:, None], head_ids + 1].mean(1)
    return {
        "own_only_location": float(own_img[0].mean()), "own_only_location_ci95": ci(h[:, 0]),
        "pairing_gain": float(g_img[0].mean()), "pairing_gain_ci95": ci(g[:, 0]),
        "own_head_gap": float(own_img[0].mean() - own_img[1:].mean()), "own_head_gap_ci95": ci(hg),
        "crossed_excess": float(g_img[0].mean() - g_img[1:].mean()), "crossed_excess_ci95": ci(score),
    }


def policy_weights(image, eligible):
    counts = np.bincount(image[eligible], minlength=int(image.max()) + 1)
    weights = np.zeros(len(image))
    weights[eligible] = 1. / (counts[image[eligible]] * np.count_nonzero(counts))
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-12)
    return weights, int(np.count_nonzero(counts))


def evaluate(raw, peaks, pop, top, truth):
    """Audit peak-window and CLM scores on the same selected queries."""
    image, attribute, points = [pop[k] for k in ("image", "attribute", "points_xy")]
    assert top.dtype == np.bool_ and top.shape == image.shape
    recipient_weights, _ = policy_weights(image, top)
    block_keys = [np.flatnonzero(attribute == a) for a in range(40)]
    compact_pos = np.empty(len(image), int)
    species_blocks = []
    species_supported = np.zeros(len(image), bool)
    for block in block_keys:
        compact_pos[block] = np.arange(len(block))
        species = truth[image[block]]
        groups = [np.flatnonzero(species == label) for label in np.unique(species)]
        same = [group for group in groups if len(group) >= 2]
        species_blocks.append(same)
        species_supported[block[np.concatenate(same)]] = True
    strict_weights, strict_images = policy_weights(image, top & species_supported)
    donor_order = pop["donors"]
    np.testing.assert_array_equal(attribute[donor_order], np.broadcast_to(attribute, donor_order.shape))
    assert (image[donor_order] != image).all()
    rows = np.arange(len(points))
    valid_point = (points >= 0).all(-1) & (points <= 224).all(-1)
    anchor_peaks = np.minimum(points[rows, valid_point.argmax(1)], 223)
    result, full_own, full_donor = {}, {}, {}
    for scorer in ("peak", "CLM"):
        own = np.empty((6, len(image)))
        donors = np.empty_like(own)
        # Keep the same recipient weights for all policies and heads. Integer
        # rounding enters only the nonuniform weighted optimization objective.
        endpoint_scale = 10**8
        endpoints = np.zeros(3, dtype=float)
        common_baseline = 0.0
        common_bounds = np.zeros((3, 2), dtype=float)
        for j, block in enumerate(block_keys):
            n = len(block)
            ix = np.arange(n)
            if scorer == "peak":
                mat = np.stack([hits(p[block][None], points[block, None]) for p in peaks]).astype(np.int16)
                denominator = 1
            else:
                mat, denominator = raw[f"clm_{j}"], SCALE
            np.testing.assert_array_equal(mat.shape, (6, n, n))
            scores = mat.astype(float) / denominator
            own[:, block] = scores[:, ix, ix]
            donors[:, block] = scores[:, ix[:, None], compact_pos[donor_order[:, block].T]].mean(2)
            contrast = scores[0] - scores[1:].mean(0)
            annotation = hits(anchor_peaks[block][None], points[block, None]).astype(np.int64)
            own_change = float(recipient_weights[block] @ np.diag(contrast))
            uniform = ((contrast.sum(1) - np.diag(contrast)) / (n - 1)) @ recipient_weights[block]
            objective = np.rint(contrast * recipient_weights[block, None] * endpoint_scale).astype(np.int64)
            low_donor, high_donor = cap(objective, annotation)
            endpoints += [own_change - uniform, own_change - high_donor / endpoint_scale,
                          own_change - low_donor / endpoint_scale]
            if not strict_weights[block].any():
                continue
            # Every policy below uses the same recipients, donor support, weights
            # and uniform same-species reference within each attribute.
            keep = np.flatnonzero(species_supported[block])
            common_index = np.ix_(keep, keep)
            common_labels = truth[image[block[keep]]]
            allowed = ~np.eye(len(keep), dtype=bool)
            same_allowed = allowed & (common_labels[:, None] == common_labels[None])
            weighted = contrast[common_index] * strict_weights[block[keep], None]
            common_cost = np.rint(weighted * endpoint_scale).astype(np.int64)
            common_annotation = annotation[common_index]
            strict = [Fraction(0), Fraction(0)]
            anchor_target = Fraction(0)
            donor_reference = 0.0
            for same in species_blocks[j]:
                group = np.searchsorted(keep, same)
                index = np.ix_(group, group)
                local_annotation = common_annotation[index]
                anchor_target += Fraction(int(local_annotation.sum() - np.trace(local_annotation)),
                                          len(same) - 1)
                if strict_weights[block[same]].any():
                    local_score = weighted[index]
                    donor_reference += (local_score.sum() - np.trace(local_score)) / (len(same) - 1)
                    lo, hi = exact_species_block(common_cost[index], local_annotation)
                    strict[0] += lo
                    strict[1] += hi
            donor_bounds = np.array([
                group_mean_donor_totals(common_cost, common_annotation, allowed, anchor_target),
                group_mean_donor_totals(common_cost, common_annotation, same_allowed, anchor_target),
                list(map(float, strict)),
            ])
            common_baseline += np.trace(weighted) - donor_reference
            common_bounds += np.trace(weighted) - donor_bounds[:, ::-1] / endpoint_scale
        nominal, lower, upper = map(float, endpoints)
        # Each policy averages 8,323 terms whose unscaled rounding errors
        # are <= 0.5 / endpoint_scale. The CLM cutoff is quantized separately.
        round_bound = len(image) / (2 * endpoint_scale) + (2 / SCALE if scorer == "CLM" else 0)
        assert lower - round_bound <= nominal <= upper + round_bound
        assert (np.diff(common_bounds[:, 0]) >= -round_bound).all()
        assert (np.diff(common_bounds[:, 1]) <= round_bound).all()
        assert ((common_bounds[:, 0] - round_bound <= common_baseline) &
                (common_baseline <= common_bounds[:, 1] + round_bound)).all()
        result[scorer] = {"sampled": schedule_bootstrap(own, donors, image, top),
                          "eligible_query_count": int(top.sum()), "images": len(pop["rows"]),
                          "uniform_excess": nominal, "attainable_range": [lower, upper],
                          "numerical_bound_error": round_bound,
                          "zero_mixture": sign_radius(nominal, lower, upper),
                          "common_support": {
                              "uniform_same_species_excess": common_baseline,
                              "eligible_query_count": int((top & species_supported).sum()),
                              "images": strict_images,
                              "ranges": {
                                  name: {"attainable_range": interval.tolist(),
                                         "zero_mixture": sign_radius(common_baseline, *interval)}
                                  for name, interval in zip(("all_species_attribute_mean",
                                                             "same_species_attribute_mean",
                                                             "same_species_per_query"), common_bounds)
                              },
                          }}
        full_own[scorer], full_donor[scorer] = own, donors
    return result, full_own, full_donor
