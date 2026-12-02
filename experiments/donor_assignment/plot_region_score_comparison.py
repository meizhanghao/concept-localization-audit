"""Draw attainable crossed-excess ranges from the frozen scorer comparison."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CALIBRATIONS = (
    ("same_species_attribute_mean", "Attribute mean", "#B75C2B", -0.18),
    ("same_species_per_query", "Per query", "#236392", 0.18),
)


def render(scores, destination):
    with mpl.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "font.size": 8.1, "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(4.8, 1.95))
        fig.subplots_adjust(left=0.165, right=0.985, top=0.865, bottom=0.345, wspace=0.16)
        for idx, (ax, key, title) in enumerate(zip(axes, ("loc", "cem"), ("Loc-CBM", "CEM"))):
            ax.set_title(f"({'ab'[idx]}) {title}", color="black", fontweight="bold", pad=4)
            ax.set_xlim(-0.08, 0.185)
            ax.set_ylim(-0.49, 1.49)
            ax.set_xticks([-0.05, 0., 0.05, 0.10, 0.15], ["−.05", "0", ".05", ".10", ".15"])
            ax.set_yticks([1, 0], ["Peak window", "CLM"])
            ax.tick_params(axis="y", length=0, pad=4)
            ax.tick_params(axis="x", length=3, width=0.6, pad=2)
            ax.axvline(0, color="#40474E", lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.axhline(0.5, color="#DEDFE2", lw=0.55, zorder=0)
            for name in ("top", "right", "left"):
                ax.spines[name].set_visible(False)
            ax.spines["bottom"].set_linewidth(0.6)
            for method, y in (("peak", 1), ("CLM", 0)):
                case = scores[key]["matching_localization_checks"][method]["common_support"]
                for rule, _, color, dy in CALIBRATIONS:
                    low, high = case["ranges"][rule]["attainable_range"]
                    ax.hlines(y + dy, low, high, color=color, lw=1.35, zorder=3)
                    ax.vlines([low, high], y + dy - 0.065, y + dy + 0.065, color=color, lw=0.8, zorder=3)
                ax.plot(case["uniform_same_species_excess"], y, marker="D", ms=3.5,
                        mfc="white", mec="#24272C", mew=0.85, ls="none", zorder=4)
        fig.supxlabel(r"Crossed excess $\Delta G$", y=0.192, fontsize=8.9)
        handles = [Line2D([0, 1], [0, 0], label=label, color=color, lw=1.6)
                   for _, label, color, _ in CALIBRATIONS]
        handles.append(Line2D([], [], label="Uniform baseline", ls="none", marker="D", ms=3.7,
                              mfc="white", mec="#24272C", mew=0.85))
        fig.legend(handles=handles, ncols=3, loc="lower center", bbox_to_anchor=(0.515, 0.014),
                   handlelength=1.7, columnspacing=1.4, frameon=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, metadata={"CreationDate": None} if destination.suffix == ".pdf" else {})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
