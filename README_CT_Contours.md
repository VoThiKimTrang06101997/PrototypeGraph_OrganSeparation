# PrototypeGraph • CT contours and overlapping organ projections

This package adds an atlas and a separate training experiment to the supplied MultiOrgan117 research code. The companion Colab already includes the Python code. The ZIP is for maintaining your own repository.

## Files to add

If you already have the MultiOrgan117 sources from the uploaded notebook, add only these seven files at the repository root, preserving the paths. None of the 17 original Python files need an edit.

| File | Responsibility |
| --- | --- |
| `run_contours.py` | Command line, stored run identity, cached inference checks and resumable case export |
| `organsep/ct_contours.py` | Prepared CT, original NIfTI mask alignment, shared voxels, plane selection |
| `organsep/contour_figures.py` | CT and DRR contours, per-organ plates, family views, error overlays and anatomical stacks |
| `organsep/contour_teacher.py` | Tiled 3D teacher segmentation and CT Dice on the prepared grid |
| `organsep/contour_metrics.py` | Independent support, attenuation, boundary, overlap and pair metrics |
| `organsep/contour_refiner.py` | Supervised corrections, selection, checkpoint recovery and paired comparisons |
| `tests/test_contours.py` | Regression checks for geometry, masks, tiles, splits, metrics, gradients and conservation |

For a clean base checkout of [PrototypeGraph_OrganSeparation](https://github.com/VoThiKimTrang06101997/PrototypeGraph_OrganSeparation) at `caf98b5c45cd94cd1b864c586d49ef959af66b9d`, extract the whole ZIP into the root containing `run.py`. It includes the matching 17 MultiOrgan117 Python files and the seven additions. Preserve any local edits before merging. `source_sha256.json` gives the SHA-256 digests for all 24 Python files. The base repository provides the shared checkpoint, geometry, model and data utilities.

Use the existing matching PyTorch and torchvision installation on Colab. For an independent Python environment, install `requirements_multi.txt`. The two commands below are sufficient to check the new functions and open the last saved scan after setting RUN.

```bash
RUN="/content/drive/MyDrive/PrototypeGraph_OrganSeperation/MultiOrgan117_Research/proposal01_small_all117_s42_pilot"
python -m unittest discover -s tests -p 'test_contours.py' -v
python run_contours.py atlas --run "$RUN" --mode cached --scope saved
```

## Practical examples

```bash
# Reference CT and predictions from the trained teacher, plus saved 2D student contours
python run_contours.py atlas --run "$RUN" --teacher

# All axial slices and all visible reference labels for a given study scan
python run_contours.py atlas --run "$RUN" --scope one --case s0425 --mode ct --stack axial

# True native mask intersections in an extracted release
RAW="/content/drive/MyDrive/PrototypeGraph_OrganSeperation/Dataset/Totalsegmentator_dataset_small_v201"
python run_contours.py atlas --run "$RUN" --scope one --case s0425 --mode ct --native "$RAW"

# Student contours for all test scans at the first held-out angle
python run_contours.py atlas --run "$RUN" --mode student --scope unseen --view 0

# Optional head training and paired evaluation
python run_contours.py train --run "$RUN" --tag edges01 --epochs 6 --lr 0.001
python run_contours.py benchmark --run "$RUN" --tag edges01
python run_contours.py atlas --run "$RUN" --mode chosen --scope test --teacher --tag edges01
```

Use `--scope all` to include the entire manifest at one angle per case. Use `--stack all --stride 1` to export all planes. To display only selected CT slices set `--slices Z Y X` using zero-based indices. In the saved scope the last inference supplies the scan and view. Select scope one for an explicit view. Cached mode requires the saved study NPZ and matching rendered view. A live student run needs the frozen encoder and text weights. The teacher uses its own 3D CT inputs and checkpoint. It does not need the student's pretrained encoders. Native mode uses the extracted files and may consume more time and RAM.

## Reading the panels

* The reference CT overview uses the slices with the largest number of visible structures. Per-structure plates use each label's largest cross-section along each axis. Small or absent structures need different slices. The CSV index records missing, empty, invalid and inactive structures.
* The CT array order is Z, Y, X. Images show anterior at the top on axial views and superior at the top on coronal and sagittal views. Image right is patient right in axial and coronal views. The original prepared label volume is exclusive. Only the native option can quantify genuine pre-resolution intersections of masks. A blank shared voxel count means it was not measured.
* When the teacher is enabled, it sees the prepared CT, scaled as in patch training. Overlapping tiles retain their central regions. Inspect seams, especially at truncated fields of view. Untrained labels cannot win the voxel classification. The teacher receives no subject-specific masks at inference. The evaluation excludes invalid reference voxels. Read `scored_grid_fraction` and `residual_valid` with CT Dice.
* The reference silhouette on the DRR uses attenuation above 0.0001. Predictions use independent support probabilities at 0.50, even when the original pipeline selected a different denoiser for layer reconstruction. The cached student arrays retain their original prompt settings. Attention, support, attenuation and CT labels have different meanings.
* A common ray has at least two scorable named structures. The residual does not contribute to these counts. A ray with three structures contributes to three pair counts. Counts describe physical projections and are distinct from the learned graph.
* CT Dice measures 3D voxel labels. DRR Dice and IoU use projected supports. Layer Dice uses the original fixed attenuation threshold. Boundary F1 uses two detector pixels. HD95 is the larger directional 95th percentile of the nearest contour distances, in pixels. Two empty masks yield no Dice value. A failed detection scores zero Dice with undefined HD95. Inspect the raw counts in `metrics.csv`.
* During paired evaluation, organ averages use valid positive references. Views are averaged within groups before groups are equally weighted. Bootstrap intervals resample paired groups. A single group receives no interval. HD95 omits missing boundaries, so always inspect detection and Dice alongside distances.

## Results and recovery

`RUN/results/contours/edges01/last_atlas.json` lists the latest output folders. Each case has an annotated CT overview, `structures.csv`, per-structure plates and optional stacks. With projection data, it adds `02_drr_overlap.png`, anatomical family pages, `metrics.csv`, `pairs.csv`, `summary.json` and a plot when pairs exist. Teacher mode adds `04_ct_teacher.png`, `teacher_ct.npz` and `teacher_3d.csv`. Source, view, model and display settings determine the export path. Repeat the command after interruption to reuse complete exports. Keep patient data, masks and saved model outputs private.

The optional correction experiment freezes the original full student. It trains an initialized identity correction with soft Dice, focal, edge, foreground, overlap and exterior losses. It preserves a nonnegative sum over all layers equal to the mixed projection. Baseline model files, calibration and selection are independent. Head training saves `latest.pt`, `previous.pt`, per-epoch snapshots, `best.pt`, `steps.jsonl` and optimizer, RNG and cursor state below `RUN/checkpoints/contours/edges01/`. Use `--archive` for a permanent copy at every step. Resume with identical settings. If changing epochs, LR, student or code, use a new contour tag.

The decision in `results/contours/edges01/decision.json` requires higher validation support Dice and no increase in foreground or available overlap MAE. Only train and ordinary validation groups are used. If no candidate qualifies, chosen mode uses the previous student. Refined mode explicitly displays the experimental candidate, including a rejected one. Both candidates appear under `paired/` with view, structure and group records. The reported differences are refined minus student. A negative MAE difference and a positive Dice difference favor refinement. The existing student uncertainty calibration does not apply to the new head.

## Interpretation of the supplied study

The upload reports a 19-scan pilot and 111 enabled structures. The full student achieved test foreground MAE 0.196532, layer Dice 0.131865 and SSIM 0.955174 on three scan groups. Foreground MAE increased to 0.214615 at unseen angles. Neither denoiser met the original validation selection criteria. Overall SSIM and numerical conservation cannot establish anatomical localization. The very small number of positive groups limits interpretation of rare structures.

Use this pilot for development. Before reporting a follow-up study, lock an independent cohort by patient ID, check for overlap with pilot subjects, document any exclusions, review disabled or resampling-lost targets and report per-structure coverage. A complete 102-scan release has its own directory. A fresh split alone does not prove independence from the pilot.

The supplied PNG preview is a visual aid based on five display rows of the original notebook, using an 8% displayed-intensity threshold. It is independent of quantitative exports. Neither the preview nor the synthetic regression checks measure clinical utility.

