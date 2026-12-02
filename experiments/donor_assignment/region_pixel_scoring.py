"""Keypoint hit probability in the highest-response one-twelfth of a CUB map."""

import torch

SIDE = 224
AREA = round(SIDE * SIDE / 12)
SCALE = 10_000


def expected_top_set_hit(large, indices, valid):
    """Expected any-keypoint CLM hit under uniform ordering of cutoff ties."""
    flat = large.flatten(1)
    cutoff = torch.kthvalue(flat, flat.shape[1] - AREA + 1, dim=1).values[:, None]
    remaining = AREA - (flat > cutoff).sum(1)
    tied = (flat == cutoff).sum(1)
    assert ((remaining > 0) & (remaining <= tied)).all()
    values = flat.gather(1, indices.flatten(1)).reshape(indices.shape)
    at = cutoff[:, :, None]
    certain = ((values > at) & valid).any(2)
    equal = ((values == at) & valid).sum(2)
    # Each query has at most two distinct visible keypoints. Uniform draws are
    # without replacement within the cutoff tie set.
    miss_once = (1 - remaining / tied)[:, None]
    miss_twice = miss_once * ((tied - remaining - 1).clamp(min=0) / (tied - 1).clamp(min=1))[:, None]
    score = torch.where(certain, 1., torch.where(equal == 2, 1 - miss_twice,
                                               torch.where(equal == 1, 1 - miss_once, 0.)))
    return (score * SCALE).round().to(torch.int16)
