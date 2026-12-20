# PrototypeGraph • Inference Explorer

The English Colab is self-contained. Open it in Google Colab and run all cells. The ZIP supports source control or a local checkout. It has the same 29 Python files as the notebook.

## What to merge

If your working tree already contains the CT Contours version, **replace one file and add five files**. The list is also in `changed_files.txt`.

| Action | Relative path | Purpose |
| --- | --- | --- |
| Replace | `run_contours.py` | Adds labelled atlas options and records display choices in a separate atlas directory |
| Add | `run_inspection.py` | Command line for branch visualizations and validation thresholds |
| Add | `organsep/organ_guide.py` | Labels, leader lines, CT views, DRR comparisons, per-size tables and offline viewer |
| Add | `organsep/branch_views.py` | Channel-level prototype, VQ block, graph, latent and diffusion analysis |
| Add | `organsep/support_study.py` | Optional global student threshold comparison with a validation lock |
| Add | `tests/test_inspection.py` | Additional regression tests |

The other 23 Python files match the uploaded CT Contours notebook exactly. All 17 Python files used by the original Research notebook also match. No training module, protocol, existing checkpoint or original model choice needs to be changed. The optional contour refinement head from the earlier notebook remains available.

For a clean checkout of [PrototypeGraph_OrganSeparation](https://github.com/VoThiKimTrang06101997/PrototypeGraph_OrganSeparation) at commit `caf98b5c45cd94cd1b864c586d49ef959af66b9d`, copy **all Python files** from the ZIP into the folder containing `run.py` with paths preserved. Keep any custom README and merge your own changes first. `source_sha256.json` describes the exact Python source files. The Colab automatically checks out the base and installs the same modules. For local use, install the dependencies in `requirements_multi.txt` with a torch and torchvision combination appropriate for the hardware.

## Quick use

```bash
RUN="/content/drive/MyDrive/PrototypeGraph_OrganSeperation/MultiOrgan117_Research/proposal01_small_all117_s42_pilot"

# Recover the original six saved panels in Colab Section 7.
# The command below adds per-channel details using the latest inference.
python run_inspection.py branches --run "$RUN" --labels heart,kidney_left,liver

# Show original and predicted outlines with a 3D teacher on prepared CT.
python run_contours.py atlas --run "$RUN" --mode cached --scope saved --guide --teacher \
    --labels heart,lung_upper_lobe_left,lung_upper_lobe_right --guide-size 3

# Export labelled regions by anatomical group with a maximum of three per image.
python run_contours.py atlas --run "$RUN" --guide --guide-size 3 --labelled-pages

# Select an individual scan and make a new student projection.
python run_contours.py atlas --run "$RUN" --mode student --scope one --case s0425 --view 0 --guide --labels kidney_left

# Generate all trained channel details from the stored projection.
python run_inspection.py branches --run "$RUN" --all-labels

# Replay both samplers at every reverse step for up to eight labels with the recorded weights.
python run_inspection.py branches --run "$RUN" --labels heart,kidney_left --all-steps

# Optional validation-only operating-point selection and held-out comparison.
python run_inspection.py thresholds --run "$RUN"
```

Use `--tag` to select the diagnostic output directory. Both tools default to `edges01`. The original 2D student estimates from a projection. The optional 3D teacher sees the CT. Ground-truth masks are used for scoring, choosing reference slices and display. A projection support mask cannot be mapped to a unique location in 3D.

## Reading and saving outputs

* `results/inspection/<tag>/last_branches.json` points to the current per-channel gallery. Each requested channel has branch estimates, prototype attention, VQ diagnostics, both denoising paths when available and a graph plot. Learned dictionary columns require an exact match to the full student checkpoint. Missing weights leave the learned matrix unavailable while retaining ID statistics. Each anatomy uses its own codebook.
* `results/contours/<tag>/last_atlas.json` lists the active cases. Inside each case the new `guide/` directory contains `focus.png`, `ct_focus.png`, `explorer.html`, `groups.csv`, and error tables wherever applicable. Original dense plots are kept as diagnostics. Open a downloaded HTML file in a browser. It is self-contained and makes no remote requests. Keep exported medical data private.
* `audit_by_label.csv` and `audit_by_size.csv` distinguish small silhouettes, large regions and CT masks touching a scan border. Bins are descriptive and use detector pixel counts. They are resolution dependent. `predicted_to_reference` above one indicates a larger predicted support, which alone cannot establish localization quality.
* `results/inspection/<tag>/thresholds/` contains the optional operating-point experiment. The old scores are preserved. The rule accepts validation rows only, aggregates views by group, retains at least 90% of the original recall, requires precision no lower than baseline and no higher count MAE, and requires higher macro support Dice. This study uses the frozen full student. It has no effect on CT segmentation, branch outputs or original model selection.
* For each projection, the first available requested label determines the CT triptych slice indices. Additional labels appear only where present in the same reference slice. CT coordinates follow the prepared RAS grid. An outline's marker lies inside its largest connected component. Every component is retained for scoring. Independent 2D supports can overlap. The aggregate overlap metric tests whether a ray encounters two or more scorable structures, irrespective of identity.
* The six historical panels use the original preview labels. The interactive outline selector changes the contour view. The detailed notebook cell can render a different named channel across every branch. For a different image, use the predict workflow, set the split and record index, and run Section 7 again. Change the atlas scope separately when making a batch.
* All-step replay runs the original sampler with a forward hook and checks the final layer against the saved output. The stored run used 20 reverse steps and retained five snapshots. Missing frames are never interpolated. The command refuses a new checkpoint or a materially different replay. The saved snapshot mode remains usable without replay. The original test and unseen results are unchanged.

## Research interpretation

The supplied validation view s0425 at 0° contains 84 scorable structures. Its support Dice was 0.2991 with boundary F1 of 0.0897. The binary overlap-region Dice was 0.8740. These metrics answer different questions. For the aorta and left autochthon, the saved pair table showed 1,342 shared reference pixels and 4,103 predicted pixels, including 2,772 extras.

Inspect the full-volume teacher separately. The first saved plate reported CT Dice of 0.005 for the heart, 0.103 for the liver and 0.000 for the left kidney. The corresponding 2D support Dice values were 0.881, 0.805 and 0.109. Check the label order, orientation, valid voxel fraction, tile seams and performance by organ and border status. Verify the no-KD comparison before attributing student gains to the CT teacher.

The original validation decision selected the full student. Neither denoising branch improved its original test foreground MAE. The pilot includes 13 training, two ordinary validation, one reserved calibration and three test scans. Six labels lack training positives. Treat this data as exploratory and reserve independent subjects for confirmation. No improvement is implied by the additional plotting or threshold study.

## Checks

```bash
python -m unittest discover -s tests -p 'test_contours.py' -v
python -m unittest discover -s tests -p 'test_inspection.py' -v
```

The supplied standalone s0425 viewer uses contours recovered from the color-coded agreement panels in the uploaded notebook. Its five available display structures and archived images are for inspection. Quantitative exports in Colab use the stored arrays. Synthetic fixtures validate the software flow only.

