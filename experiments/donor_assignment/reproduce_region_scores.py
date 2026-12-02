"""Reproduce the CUB peak-window and CLM comparison from archived scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from .donor_assignment import fingerprint, read_arrays, write_json
from .region_score_audit import evaluate


def verify(actual, expected, location=""):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Result fields differ at {location}")
        for key in expected:
            verify(actual[key], expected[key], f"{location}/{key}")
    elif isinstance(expected, (float, list)):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=location)
    elif actual != expected:
        raise ValueError(f"Result differs at {location}: {actual!r} versus {expected!r}")


def run(repo):
    folder = repo / "experiments/donor_assignment/data"
    paths = json.loads((folder / "region_input_hashes.json").read_text(encoding="utf-8"))
    for path, sha256 in paths.items():
        if fingerprint(repo / path) != sha256:
            raise ValueError(f"Input checksum differs: {path}")

    context = repo / "data/core_audit/data"
    pop = read_arrays(context / "new_CUB_context.npz")
    truth = read_arrays(repo / "data/extensions/donor_species.npz")["species"]
    pop["rows"] = np.arange(len(truth))
    pop["attribute"] = pop["group"]
    archive = read_arrays(folder / "region_scores.npz")
    output = {}
    for model, name in (("loc", "native_LocCBM"), ("cem", "released_CEM")):
        peaks = read_arrays(context / f"new_CUB_{name}.npz")["peaks"]
        maps = {f"clm_{j}": archive[f"{model}_clm_{j}"] for j in range(40)}
        estimates, _, _ = evaluate(maps, peaks, pop, archive[f"{model}_top"], truth)
        output[model] = {"matching_localization_checks": estimates}
    expected = json.loads((folder / "region_expected.json").read_text(encoding="utf-8"))
    verify(output, expected)
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("results/region_comparison.json"))
    args = cli.parse_args()
    result = run(Path(__file__).resolve().parents[2])
    write_json(args.output, result)
    print(f"Reproduced peak-window and CLM estimates and policy ranges for both checkpoints: {args.output}")


if __name__ == "__main__":
    main()
