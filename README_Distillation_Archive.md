# ProtoGraph-OrganSep — Ray-aligned 3D-to-2D knowledge distillation

Implementation for **Multi-Prototype Contrastive Learning for Separation of Overlapping Organs in 2D Medical Images**. Based on the uploaded 27-page `Research Proposal_Organ.pdf`, especially sections III–VII and Figure 2. The primary target is quantitative organ-specific log-attenuation, NOT segmentation masks or an ordinary RGB X-ray.

## 1. Download one dataset

**TotalSegmentator Small v2.0.1** — 102 CT studies, approximately 3.2 GB, existing NIfTI annotations. Record: https://doi.org/10.5281/zenodo.10047263

Archive: https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip?download=1

The archive is not bundled. Review the record's license and usage terms. Not all studies cover all three organs; the accepted count must come from actual screening. No manual annotation is required. The automatic checks cannot certify that an organ is completely in the field of view. For a scientific experiment, audit acquisition coverage and patient identity metadata, not just nonzero mask volumes. Verify that subject identifiers correspond to independent patients, and do not mix the small subset with the full TotalSegmentator release as independent external data.

Expected layout (nested archive folder names are supported):

```
raw/.../s0001/ct.nii.gz
raw/.../s0001/segmentations/heart.nii.gz
raw/.../s0001/segmentations/liver.nii.gz
raw/.../s0001/segmentations/lung_upper_lobe_left.nii.gz
raw/.../s0001/segmentations/lung_lower_lobe_left.nii.gz
raw/.../s0001/segmentations/lung_upper_lobe_right.nii.gz
raw/.../s0001/segmentations/lung_middle_lobe_right.nii.gz
raw/.../s0001/segmentations/lung_lower_lobe_right.nii.gz
```

## 2. Environment

Python 3.10–3.12 and PyTorch 2.2+. Install a CUDA-enabled torch build appropriate for your GPU from https://pytorch.org/get-started/locally/; then `pip install -r requirements.txt`. A Google Colab GPU runtime is supported by the included standalone notebook. The pipeline uses nibabel/SciPy instead of MONAI/SimpleITK for the initial canonical affine resampling. The renderer is a custom PyTorch cone-/parallel-ray midpoint quadrature renderer using `grid_sample`, not DiffDRR/DeepDRR; this makes the same operator available for CT target and teacher-feature projection. No network dependency for the model itself.

## 3. Run the real data experiment (from source root)

```bash
python run.py download --out data
# Or manually unzip the archive into data/raw, then skip download.
python run.py prepare --raw data/raw --out work --max-axis 112
# Inspect work/audit.csv, work/splits.json, and actual coverage before running.
# For stricter automatic edge exclusion add --reject-border (still not proof of full coverage).
python run.py render --root work --size 128 --samples 192 --angles 0 15 -15 90 --geometry cone
python run.py teacher --root work --out runs/teacher.pt --channels 16 --epochs 10 --patch 48 --patches 4
python run.py cache --root work --teacher runs/teacher.pt --out work/teacher_cache

# Matched student capacity, seed, input, training budget and patient split.
python run.py student --root work --out runs/KD0 --mode none --epochs 20
python run.py student --root work --cache work/teacher_cache --out runs/KD1 --mode global --epochs 20
python run.py student --root work --cache work/teacher_cache --out runs/KD2 --mode ray --epochs 20
# Choose checkpoint using validation MAE. Test only after freezing choices.
python run.py evaluate --root work --checkpoint runs/KD0/best.pt --out runs/KD0_test
python run.py evaluate --root work --checkpoint runs/KD1/best.pt --out runs/KD1_test
python run.py evaluate --root work --checkpoint runs/KD2/best.pt --out runs/KD2_test
```

All runtime commands accept `--device cpu` or `--device cuda` (default auto). If memory is limited, lower `--batch`, `--max-axis`, `--size` or renderer `--chunk`. Rebuild projections and teacher cache after changing geometry, preprocessing or teacher checkpoint. Use a new work directory for different experiments. Colab's local disk is temporary; copy outputs to persistent storage before disconnecting. For actual research use more epochs, seeds, higher resolution, numerical convergence checks on ray sample count and appropriate confidence intervals.

## 4. Advanced pilot extensions (after testing KD)

```bash
# Direct nonnegative regression comparison (no hard measurement constraint)
python run.py student --root work --out runs/direct --mode none --direct --epochs 20
# Matched advanced model without KD and with KD (same flags / capacity)
python run.py student --root work --out runs/adv_none --mode none --advanced --vq --equivariance --epochs 20
python run.py student --root work --cache work/teacher_cache --out runs/adv_ray --mode ray --advanced --vq --equivariance --epochs 20
python run.py student --root work --cache work/teacher_cache --out runs/adv_full --mode full --advanced --vq --equivariance --epochs 20
# Remove --vq for a VQ ablation; use --prototypes 1 for single prototype comparison.
```

`--equivariance` trains a detector-plane horizontal reflection consistency loss, NOT a proof of equivariance for arbitrary 3D camera pose. `--advanced` enables the organ-prototype bank, graph relation attention, organ-dependent Haar wavelet bands and coordinate attention. `--vq` enables a trainable vector-quantized latent codebook and commitment loss; this is **not** a complete pretrained/adversarial VQGAN. `--mode full` adds semantic source fraction supervision, shared-anchor prototype KL, overlap-weighted relational KD, hard-negative cross-modal contrastive KD and filter KD (latter two prototype/filter terms are available when advanced). This is a bundled exploratory KD configuration, not the full independent KD3–KD7 ladder in the manuscript.

## 5. Physics and KD

- Organ order: heart, both lungs, liver, residual. Existing lobe masks are merged; collisions resolved using heart > lung > liver > residual. The labels partition each resampled CT voxel. Original affine is retained in each volume cache. HU clipping and fixed idealized water attenuation (0.02 mm^-1) are a modeling choice, not a calibrated real-X-ray system.
- Each ray integral uses shared trilinear samples and physical millimeter step lengths. The four masked attenuation fields are independently summed and compared against the mixed projection. Cone geometry is centered and idealized, not patient acquisition metadata. Sample count and CT resolution should be tested for convergence.
- Teacher is a lightweight 3D CNN trained only on the training-subject masks. Its dense voxel features are integrated as `project(mu * mask_k * feature) / Y_k`; unsupported rays are masked out of the KD loss. The global comparison uses attenuation-weighted organ pooling; the ray mode uses normalized dense feature MSE. Student never receives the CT/masks or teacher features during inference.
- Nonnegative measurement-conditioned decoder predicts softmax fractions times the measured nonnegative log-attenuation. Conservation does not prove correct separation; directly supervise and evaluate every source. Source presence is a soft gate, not a perfect absence guarantee.
- Uncertainty uses a heteroscedastic head (detached residual targets) and one validation-only multiplicative scale. This does not make the predictions clinically reliable or distribution-free calibrated.

## 6. Inference and outputs

```
python run.py infer --checkpoint runs/KD2/best.pt --input work/projections/<subject>/view000.npz --out outputs/prediction
```

The input must be a calibrated nonnegative log-attenuation array (`mixed` in NPZ or NPY), NOT an arbitrary display-normalized PNG/JPEG. The eight output panels are mixed, heart, lungs, liver, residual, reconstructed, contour overlay and uncertainty. `metrics.json` aggregates per-view metrics within each patient before averaging across patients. `per_view.csv` reports organ MAE/RMSE, support MAE/Dice/Brier, 95% uncertainty coverage, n=0/1/2/3 named-organ overlap-bin error, conservation and risk at retained coverages. No-bin cases are null, not zero. Timing is device-dependent and does not include preprocessing. For meaningful uncertainty comparisons evaluate calibration and risk-coverage across sufficient held-out patients.

## 7. Implemented vs planned

| Proposal item | This release |
|---|---|
| CT-to-DRR and same-ray target conservation | Implemented; idealized numerical renderer |
| Spatial 3D teacher; 2D student; global and ray-aligned KD | Implemented |
| Exact-sum decoder, support head, uncertainty | Implemented |
| Multi-prototype, graph, adaptive DWT, coordinate attention | Lightweight advanced modules |
| Detector-plane equivariance | Reflection training consistency, not arbitrary 3D geometry |
| Source fractions, prototype/graph/contrastive/filter KD | Combined exploratory mode |
| RAD-DINO, DINOv3, ConvNeXt, pretrained nnU-Net/TotalFM | Not implemented; initial CNN teacher and U-Net-like student only |
| Full VQGAN adversarial/perceptual pretraining | Not implemented; VQ codebook pilot only |
| Full independent filter/KD ablation ladder, CT-ORG external evaluation, real X-ray validation | Not implemented; requires further data and experiment design |
| DLT/RANSAC, VLM prompting, diffusion, multi-view joint inference | Not implemented |

## 8. Verified local smoke test

```
python -m unittest discover -s tests -v
python run.py synthetic --out toy --n 6 --size 24
python run.py render --root toy --device cpu --size 24 --samples 32 --angles 0 20 --chunk 256
python run.py teacher --root toy --out toy/teacher.pt --epochs 1 --patches 1 --patch 24 --channels 8 --device cpu
python run.py cache --root toy --teacher toy/teacher.pt --out toy/cache --device cpu
python run.py student --root toy --cache toy/cache --out toy/KD2 --epochs 1 --mode ray --channels 8 --device cpu
python run.py evaluate --root toy --checkpoint toy/KD2/best.pt --out toy/eval --device cpu
```

The packaged smoke_results are from six artificial phantoms, four train / one val / one test. The CPU pipeline, global and ray KD, advanced combined KD, and teacher-free inference completed. These are software checks, **not clinical scans, research findings, or evidence KD improves accuracy**. The real TotalSegmentator archive was not downloaded or trained in the authoring environment; the NIfTI ingestion and CUDA/Colab paths need testing on your machine. No external patient data included.
