"""Render the original CUB Loc-CBM example and cohort contrasts from cached peaks."""
import argparse
import os
from pathlib import Path

import numpy as np

from .render import BASE, PAPER_FONT, load_images, sha256


BLUE, RUST, CYAN, INK = "#2166ac", "#b54831", "#00d4e8", "#27323f"


def compute(data_root, example):
    from audit.core import score_case
    from audit.io import check_expected, load_arrays, read_json
    from audit.metrics import keypoint_hit

    core = data_root / "core_audit"
    checksums = read_json(data_root / "checksums.json")["files"]
    manifest = read_json(core / "manifest.json")
    case = next(row for row in manifest["cases"] if row["name"] == "old_CUB_LocCBM")
    for name in ("manifest.json", "expected_results.json", case["shared"], case["file"]):
        if sha256(core / name) != checksums[f"core_audit/{name}"]:
            raise ValueError(f"Input checksum mismatch: {name}")
    arrays = load_arrays(core / case["shared"])
    peaks = load_arrays(core / case["file"])["peaks"]
    points, schedules = arrays["points_xy"], arrays["donors"]
    random_heads, donors = len(peaks) - 1, len(schedules)
    own = keypoint_hit(peaks, points)
    donor = keypoint_hit(peaks[:, schedules], points[None]).sum(axis=1)
    trained_own = own[0].astype(int)
    random_own = own[1:].sum(axis=0)
    random_donor = donor[1:].sum(axis=0)
    # Compare signs as integer hit counts at a common denominator.
    gain = donors * trained_own - donor[0]
    head_gap = random_heads * trained_own - random_own
    reference = donors * random_own - random_donor
    excess = random_heads * gain - reference
    both_positive = (gain > 0) & (head_gap > 0)
    candidates = np.flatnonzero(both_positive & (excess < 0))
    query = example["query_index"]
    if candidates.size != 1 or candidates[0] != query:
        raise ValueError(f"Illustrated query no longer matches its selection rule: {candidates}")

    cohort, _ = score_case(case, core, report_head_gap=True)
    expected = read_json(core / "expected_results.json")[case["name"]]
    check_expected(cohort, expected)
    hit_counts = np.array([[trained_own[query], donor[0, query]],
                           [random_own[query], random_donor[query]]])
    totals = np.array([[1, donors], [random_heads, random_heads * donors]])
    query_peaks, query_points = peaks[:, query], points[query]
    record = dict(
        query_index=query, image_id=example["recipient_image_id"],
        keypoints_xy=query_points.tolist(), peaks_xy=query_peaks.tolist(),
        cohort_case=case["name"],
        cohort_queries=peaks.shape[1], cohort_photos=len(np.unique(arrays["image"])),
        both_positive_queries=int(both_positive.sum()), negative_excess_queries=len(candidates),
        hit_counts=hit_counts.tolist(), totals=totals.tolist(),
        G=float(gain[query] / donors), H_own=float(head_gap[query] / random_heads),
        G_reference=float(reference[query] / totals[1, 1]),
        delta_G=float(excess[query] / totals[1, 1]),
        cohort=cohort,
    )
    y, x = np.mgrid[:224, :224]
    window = keypoint_hit(np.stack((x, y), axis=-1), query_points)
    return record, query_peaks, window


def draw(record, rgb, peaks, window, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patheffects import withStroke
    from matplotlib.ticker import FormatStrFormatter

    plt.rcParams.update({**PAPER_FONT, "font.size": 7.4, "text.color": INK})
    fig = plt.figure(figsize=(4.8, 2.74))
    fig.text(.014, .98, "(a) One CUB query with a yellow throat",
             weight="bold", va="top", fontsize=8.2)
    photo = fig.add_axes((.015, .452, .263, .446))
    photo.imshow(rgb)
    photo.set_autoscale_on(False)
    # Include the contour where accepted pixels reach the crop boundary.
    photo.contour(np.arange(-1, window.shape[1] + 1),
                  np.arange(-1, window.shape[0] + 1),
                  np.pad(window, 1), [.5], colors=[CYAN], linewidths=.9)
    photo.set_axis_off()

    markers = [(peaks[1:], "o", RUST, "Random peaks"),
               (peaks[:1], "x", BLUE, "Trained peak")]
    for points, symbol, color, _ in markers:
        line, = photo.plot(points[:, 0], points[:, 1], marker=symbol, ls="none",
                           markerfacecolor="none", color=color, markersize=4.1,
                           markeredgewidth=1.1)
        line.set_path_effects([withStroke(linewidth=2.4, foreground="white")])
    photo.legend(handles=[
        Line2D([], [], marker=symbol, ls="none", markerfacecolor="none",
               markeredgecolor=color, markersize=4, label=label)
        for _, symbol, color, label in reversed(markers)],
        loc="upper center", bbox_to_anchor=(.5, .01), fontsize=6.4,
        frameon=False, ncol=2, handletextpad=.15, columnspacing=.55)

    count_axis = fig.add_axes((.320, .591, .663, .299))
    count_axis.set_axis_off()
    table = count_axis.table(
        cellText=[[label, *(f"{hit}/{total}" for hit, total in zip(hits, totals))]
                  for label, hits, totals in zip(
                      ("Trained", "Random"), record["hit_counts"], record["totals"])],
        colLabels=["Head", "Own image", "Donor maps"], colWidths=[.31, .32, .37],
        cellLoc="center", bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    for (row, _), cell in table.get_celld().items():
        cell.visible_edges = "BT" if row == 0 else "B" if row == 2 else ""
        cell.set_edgecolor("#bdc7d1")
        cell.set_linewidth(.55)
        cell.get_text().set_color([INK, BLUE, RUST][row])
        cell.get_text().set_weight("bold" if row == 0 else "normal")
    fig.text(.33, .548, f"Pairing gain {record['G']:+.3f}    "
                        f"Own head contrast {record['H_own']:+.3f}", fontsize=7.3)
    fig.text(.33, .490, f"Random-head gain {record['G_reference']:+.3f}", fontsize=7.3)
    fig.text(.665, .490, f"Crossed excess {record['delta_G']:+.3f}".replace("-", "\u2212"),
             color=RUST, weight="bold", fontsize=7.7)

    fig.text(.014, .354, f"(b) Original Loc-CBM cohort ({record['cohort_queries']:,} queries)",
             weight="bold", va="top", fontsize=8.2)
    axis = fig.add_axes((.294, .105, .445, .203))
    axis.axvline(0, color="#687583", lw=.8, ls="--")
    fig.text(.763, .319, "Estimate [95% CI]", weight="bold", fontsize=7.2)
    cohort = record["cohort"]
    for y, (point_key, interval_key, color) in enumerate([
        ("delta_G", "image_head_ci95", RUST),
        ("head_gap_own", "head_gap_own_ci95", BLUE),
        ("G", "G_ci95", BLUE),
    ]):
        estimate = cohort[point_key]
        low, high = cohort[interval_key]
        axis.hlines(y, low, high, color=color, lw=1.35)
        axis.plot(estimate, y, "o", ms=4.0, color=color)
        values = f"{estimate:.3f} [{low:.3f}, {high:.3f}]".replace("-", "\u2212")
        axis.text(1.054, y, values, transform=axis.get_yaxis_transform(),
                  va="center", fontsize=7.2, color=color)
    axis.set(ylim=(-.46, 2.48), xlim=(-.025, .183), xticks=[0, .05, .10, .15])
    axis.set_yticks([0, 1, 2], [r"Crossed excess $\Delta G$", r"Own head contrast $H_{\mathrm{o}}$",
                               r"Pairing gain $G$"])
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.tick_params(axis="y", length=0, labelsize=7.1)
    axis.tick_params(axis="x", length=2, color="#7b8793", labelsize=7.1)
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#bdc7d1")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cub-root", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, default=BASE.parents[1])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str((args.out_dir / ".mplconfig").resolve())
    from audit.io import read_json, write_json
    import matplotlib

    matplotlib.use("Agg")
    metadata = BASE / "data/crossed_example.json"
    manifest = read_json(BASE / "manifest.json")
    if sha256(metadata) != manifest["files"]["data/crossed_example.json"]:
        raise ValueError("Crossed example metadata checksum mismatch")
    example = read_json(metadata)
    record, peaks, window = compute(args.audit_root / "data", example)
    rgb = load_images(args.cub_root, None, [example])[0][0]
    draw(record, rgb, peaks, window, args.out_dir / "crossed_example.pdf")
    write_json(args.out_dir / "crossed_example_verification.json", record)


if __name__ == "__main__":
    main()
