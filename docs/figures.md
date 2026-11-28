# Manuscript figures

The figures use programmatic diagrams or numerical rendering. Dataset images
and model maps are not produced by a generative image model.

| Figure | Rendering | Evidence and scope |
| --- | --- | --- |
| Audit overview | Pillow and Matplotlib | Combines the audit workflow with the four recorded maps and hits for one CUB query. |
| Scoring geometry | Pillow and Matplotlib | Shows the annotations, acceptance regions and scored peaks for the CUB and FunnyBirds examples. |
| Diagnostic plots | Matplotlib | Plots spatial agreement, image-pairing gains and conditional reference intervals from archived audit results. |
| Crossed-audit example | Pillow and Matplotlib | Shows four hit rates for a CUB query and the paired intervals for the original 1,018-query Loc-CBM cohort. |
| Eligibility and calibrated ranges | Pillow and Matplotlib | Illustrates a co-present pair and visualizes the fixed-recipient bridge and the four calibrated policy ranges. |

## Replot the crossed-audit figure

Run the [crossed example command](../experiments/figures/README.md#crossed-audit-example-and-original-cohort)
with a separate CUB installation. The same cached peaks and donor schedules
give the four hit rates for the selected query and the original cohort results.

## Replot the source examples for the overview and geometry figures

The [figure bundle](../experiments/figures/) includes frozen model maps, scored
peaks, acceptance regions, original image identifiers, pixel checksums and the
executed research generator. The portable replot command reads separately
obtained source datasets; no source RGB arrays are bundled.

```bash
python experiments/figures/render.py --cub-root /path/to/CUB_200_2011 --funnybirds-zip /path/to/FunnyBirds.zip --out-dir results/four_cells
```

Read the bundle README for preprocessing and scope. This command regenerates
the **display from frozen maps**; it does not rerun model inference or training.
The author-side provenance audit additionally checks both datasets' example
maps against fresh checkpoint inference and matches all eight plotted peaks.

All four map panels overlay the **recipient** image. A donor panel deliberately
uses the donor's map without recipient-keypoint alignment. Cyan contours show
the scoring acceptance region, not a semantic attribute mask. Colors use
independent min/max scaling per map, so brightness is not comparable across
panels. The illustrated first-in-array cases are not selected for high scores.

The CUB row uses the released Loc-CBM, whereas the FunnyBirds row uses the
trained ResNet-18 seed 0 concept model. Neither row proves that a heatmap has
identified the semantic content of the named concept.
