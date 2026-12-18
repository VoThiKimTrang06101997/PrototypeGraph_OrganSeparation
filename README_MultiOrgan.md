# PrototypeGraph for 117 anatomical structures

An additive research extension for [VoThiKimTrang06101997/PrototypeGraph_OrganSeparation](https://github.com/VoThiKimTrang06101997/PrototypeGraph_OrganSeparation) at commit `caf98b5c45cd94cd1b864c586d49ef959af66b9d`.

## Install

The English Colab contains all nine Python files, installs the original repository at the tested revision and runs this workflow. Use the ZIP if you want to edit the Python files or add them to GitHub. Extract the contents at the repository root alongside the existing `run.py`. All paths are new. Keep the upstream package including `organsep/__init__.py`. Run the new commands with `run_multi.py`. Original four-source commands and checkpoints remain independent.

| New file | Responsibility |
| --- | --- |
| `run_multi.py` | Entry point for each stage and the full study |
| `organsep/multi_config.py` | Source names, groups, defaults, config checks, experiment identity |
| `organsep/multi_data.py` | NIfTI and ZIP inventory, scan grouping, coverage audit, geometry and compact projection storage |
| `organsep/multi_model.py` | Teacher, student, prototypes, graph, Haar gates, pretrained features, VQGAN and conditional DDIM |
| `organsep/multi_losses.py` | Support, overlap, quadrant, distillation, reconstruction and adversarial objectives |
| `organsep/multi_train.py` | Training, validation, model selection by epoch, recovery and CT teacher cache |
| `organsep/multi_eval.py` | Validation decision, held-out angles, confidence intervals and paired ablations |
| `organsep/multi_visual.py` | One-image inference, quantitative arrays and paginated figures |
| `tests/test_multi.py` | Small synthetic NIfTI tests, including interrupted and corrupted checkpoints |

The extension reuses the original `Teacher3D` encoder, CNN blocks, pretrained vision wrapper, VQGAN encoder/decoder, patch discriminator, reference projection, HU conversion, atomic writers and journal. The fixed four-channel model, metrics, losses and denoiser remain available through the original entry point. The new entry point handles the different channel count throughout. Never point the new run at an old checkpoint folder.

## Local commands

Use Python 3.10+ and a compatible CUDA PyTorch and torchvision pair. Colab keeps its installed PyTorch. The offline CNN configuration needs no Hugging Face account. Start at the repository root.

```bash
python -m pip install -r requirements_multi.txt
python -m unittest discover -s tests -p 'test_multi.py' -v
python run_multi.py all --config multi_config.example.json
```

Edit the three paths in the example configuration before launching locally. The file uses Google Colab paths initially. The Python module provides defaults for omitted settings. Use a different run folder for every new protocol. The command above executes preparation, rendering, training, validation, inference, the locked test and selected ablations. To run single stages, use the same configuration in this order.

```bash
python run_multi.py prepare --config multi_config.example.json
python run_multi.py render --config multi_config.example.json
python run_multi.py teacher --config multi_config.example.json
python run_multi.py cache --config multi_config.example.json
python run_multi.py student --config multi_config.example.json
python run_multi.py diffusion --config multi_config.example.json
python run_multi.py select --config multi_config.example.json
python run_multi.py infer --config multi_config.example.json --split val --index 0
python run_multi.py test --config multi_config.example.json
python run_multi.py ablations --config multi_config.example.json
```

For one external sample, use `python run_multi.py infer --config multi_config.example.json --input sample.npz`. Supply `mixed` as float log-attenuation in the same geometry and units, shape H×W or 1×H×W. Supply no CT and no masks. The model still needs the saved run manifest, selected weights and compatible source code. A PNG or JPEG alone lacks this calibration.

## Dataset protocol

- [Small v2.0.1](https://doi.org/10.5281/zenodo.10047263) has an expected 102 scans before screening. [Full v2.0.1](https://doi.org/10.5281/zenodo.10047292) has an expected 1,228 scans. Supply a directory of scan folders or a ZIP with the same structure. Keep the release name, raw input and extraction state stable across restarts. The provided notebooks use existing Drive data.
- Within a scan folder the expected files are `ct.nii.gz` and `segmentations/<label>.nii.gz`. See `labels_117.csv` for the exact [TotalSegmentator mask names](https://github.com/wasserth/TotalSegmentator). The internal indices use the order in that file. Five lung lobes, individual ribs and vertebrae have distinct channels. The optional `core18` preset uses a smaller subset. Each preset adds one residual.
- The default verifies release size and all selected mask files. If the upload is incomplete, finish it first. Only intentionally partially labeled datasets should use `strict_masks=false`. Empty and missing labels are skipped for the corresponding direct targets. A verified empty observation may be supplied using a CSV with columns `subject,label`. Never infer absence solely from a missing file. Completely empty scans are excluded. Border labels retain the visible part and are flagged. Affected scans can be identified in `results/coverage.csv`.
- The CT grid uses physical RAS coordinates. Exclusive ownership of overlapping 3D voxels prioritizes kidney cysts, the atrial appendage, spinal cord and vertebra S1, then follows the label order. The coverage report counts removed overlapping voxels. Distinct 3D structures can still project to the same 2D pixel. Verify this priority and grid resolution for your particular research question.
- Residual includes attenuation outside the chosen masks within the recorded field of view. Its direct target is suppressed for missing or resampling-lost labels. It may include other tissue or structures outside the annotation set. Never interpret this layer as prediction error.
- Use a de-identified `subject,patient` CSV to group repeated scans from one person. Without one the reported unit is a scan. Do not report patient-disjoint results in that case. The split uses its own seed, includes each group in only one partition and is independent of model initialization. The study uses a custom split. Report this explicitly if comparing to a published protocol.
- No positive training observations for a label means the channel is disabled for that run. Review the raw inventory, post-grid counts and evaluation denominators separately. Availability of 117 labels in the schema does not imply full coverage in each scan.

## Architecture and analysis

1. Train a 3D CT teacher on patches centered on sampled structures. Select the teacher by validation patch loss. Cache global organ descriptors and attenuation-weighted rays from training CTs only.
2. Train the U-Net student on individual DRRs using family, organ and four relative quadrant prototypes, trainable graph attention biased by estimated overlap, gated Haar bands, optional RAD-DINO and CLIP, and a per-structure VQ dictionary. The VQ reconstruction is a coarse fraction estimate. Its discriminator uses observed positive channels. The student receives only the sensor image at prediction time.
3. Learn a velocity-based conditional diffusion process for low-resolution fraction corrections. The Laplace uncertainty head controls where corrections are applied. Nonnegative renormalization and a bounded blend limit the change. The default schedule uses 100 training noise levels and 20 DDIM updates. Intermediate frames show estimated clean layers. The network cannot guarantee physical or clinical correctness from one projection.
4. Select the unrefined and refined candidate checkpoints by validation foreground MAE. Lock the refined model only when it improves validation foreground MAE without increasing the available overlap error or macro image MAE. Test on unseen groups and also on their withheld angles. No test score enters this decision.
5. Compare the full student to the baseline and the specified controls. `single_proto` removes part diversity, `no_proto` removes the hierarchy, `no_cross` removes learned query-key weights while preserving overlap bias, `no_graph` removes graph messages, and `no_overlap` removes both overlap-specific loss terms and the graph bias. Further controls remove VQGAN, KD, frequency features, vision or text. The last two are skipped when their corresponding backbones are disabled. Report parameter counts from each checkpoint configuration. Some controls remove groups of components rather than isolating one coefficient.

## Metrics and interpretation

- `fg_mae` is MAE on the true support of each observed structure. `overlap_fg_mae` restricts that support to rays crossing two or more observed named structures. `mae` covers the whole detector per named positive source. Residual has its own metric. Input conservation is a numerical check.
- `layer_dice` thresholds the estimated and reference layers at 0.0001 log-attenuation. `support_dice` thresholds a separate student support head at 0.5. The student-only Brier score and Laplace interval coverage do not assess refined uncertainty. PSNR and SSIM use the fixed transformation 1 − exp(−Y), with a unit display range and a 7 × 7 local SSIM window.
- Average positive observed structures within a view, views within a group, then groups. Per-structure reports also retain eligible verified negative records. Unavailable metrics are blank. A 95% interval requires at least two groups. The paired bootstrap resamples group differences with replacement. Single-cohort results are preliminary. Repeat with multiple initialization seeds and freeze your analysis choices before using a separate confirmation cohort.
- Heatmaps display the spatial pooling weights, four assignment probabilities modulated by those weights and optional CLIP text similarities. The training targets for the four parts are relative quadrants, not clinician-labeled anatomy. Graph weights and attention visualizations are descriptive.

## Recovery and storage

Re-run any stage with the same paths, inputs, source and protocol. There is one writer per run. The input identity uses file sizes and timestamps for folders, or ZIP entry sizes and CRCs for archives. Generated caches have SHA-256 sidecars. Keep prepared outputs with the run. Do not edit source data in place.

`save_steps=1` commits a rolling snapshot per optimizer batch and all step metrics. The upstream journal keeps the previous generation, a file per completed epoch and an independent best model. Model, optimizer, discriminator, step cursor, epoch state and random states are restored. Set `archive_steps=true` to retain each committed step as a permanent file. This can consume very large Drive quotas. Any unfinished or uncommitted write may be replayed. Identical GPU results across devices or PyTorch versions cannot be guaranteed.

The local cache is disposable. The raw release, prepared scans, projections, teacher cache, checkpoints, metrics, plots and exported arrays should remain on Drive. Google Drive can be slow for large numbers of small files. The full set of ablations may require multiple sessions. The code does not keep a Colab session alive.

## Scope of verification

The included synthetic tests cover the input count guard, missing and empty masks, ZIP and folder ingestion, patient grouping, 117-layer and 18-layer modes plus residual, both ray geometries, CPU training, previous-checkpoint recovery, model selection, inference and held-out evaluation. They check software behavior only. Validate real scan coverage, GPU memory, throughput, pretrained model access and image quality in your own Colab session before reporting results.
