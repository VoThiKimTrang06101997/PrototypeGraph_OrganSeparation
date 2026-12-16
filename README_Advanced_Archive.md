# ProtoGraph-OrganSep — Advanced + Automatic Resume

Research implementation extending the earlier distillation project. Primary task: predict four quantitative log-attenuation layers (heart, lungs, liver, residual) from a single calibrated CT-derived DRR. Training-only 3D teacher and existing anatomical masks; no CT, masks or teacher at deployment. Research prototype, not clinically validated.

## Download data
TotalSegmentator Small v2.0.1 (102 CT studies before screening, ~3.2 GB):
- https://doi.org/10.5281/zenodo.10047263
- https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip?download=1

Use the existing NIfTI masks; no manual annotation is required. Screen for all target organs, verify patient independence and field of view. Occupancy/edge screening is not proof of complete organ coverage. The code uses nibabel/SciPy and a custom torch ray-integration renderer (not DiffDRR or DeepDRR). Train/validation/test are split by subject directory before rendering. CT-ORG is not automatically imported by this release. Do not use this code to diagnose patients.

## Added technical modules

- **VQGAN:** trainable two-level encoder, learned codebook, nearest-neighbor quantization and straight-through estimator, decoder, patch discriminator (hinge adversarial loss), L1 reconstruction, VGG LPIPS perceptual loss, codebook/commitment losses. Continuous and quantized latent features fuse with the student encoder. Codec learns mixed display images and per-source attenuation fractions using training-only targets. Not an imported pretrained VQGAN checkpoint. `--vq` retains the original pilot and is mutually exclusive with `--vqgan`. `--perceptual pyramid` is an offline test alternative, not pretrained LPIPS.
- **RAD-DINO / DINOv3:** real Hugging Face pretrained weights, frozen patch-token feature extractors and trainable fusion adapters. Whole detector image is resized (no center crop) and model mean/std used. RAD-DINO: https://huggingface.co/microsoft/rad-dino ; DINOv3: https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m . DINOv3 may require license acceptance and a Hugging Face token. No silent random-weight fallback. The resolved revision is recorded when available. The CNN baseline is the original lightweight U-Net-like network, not a full ConvNeXt implementation.
- **VLM:** actual CLIP image and text encoders (https://huggingface.co/openai/clip-vit-base-patch32); anatomical prompts, frozen image-text similarity and learnable text-to-organ adapters. This is a semantic guidance module, not a generative radiology VLM, VQA system or validated organ classifier. Scores are not calibrated presence probabilities.
- **Latent diffusion:** separate trainable conditional DDPM noise predictor, cosine noise schedule, frozen VQGAN encoder/decoder from the selected student. Diffusion learns organ-fraction latents conditioned on deterministic student estimates; sampled latents are quantized and decoded, normalized across the four sources, and multiplied by the measured log-attenuation. This preserves nonnegativity and measured sum. It is a compact research implementation, not pretrained Stable Diffusion. Generative source fidelity is unknown. Compare deterministic student vs diffusion; base student contour/support and uncertainty heads are not calibrated for diffusion. Diffusion evaluation excludes misleading calibration/risk/contour metrics and labels the base-head outputs separately.
- **Retained:** dense 3D CT teacher, attenuation-weighted same-ray projection, global/ray/full KD, semantic/graph/prototype/contrastive/filter KD, multi-prototype contrastive objective, Haar LL/LH/HL/HH adaptive gates, graph reasoning, coordinate attention, nonnegative exact-sum decoder, presence and uncertainty modeling. Equivariance is detector-plane horizontal reflection consistency, not general 3D view equivariance. Optional multi-view consistency is not implemented as a separate joint loss.

## Install
Use Python 3.10+ and a compatible CUDA PyTorch/torchvision pair. On Colab, retain preinstalled CUDA torch and torchvision; the notebook installs other dependencies. For local use, install the appropriate PyTorch wheel, then `pip install -r requirements.txt`. LPIPS needs torchvision and downloads VGG weights. Set `HF_HOME` and `TORCH_HOME` to persistent directories. For gated DINOv3 access, accept the model terms on Hugging Face and configure `HF_TOKEN` in your environment (never hard-code credentials).

## Colab quick start
Open the standalone `.ipynb`. Mount Drive, choose a persistent project directory and run cells in order. Default: real dataset, RAD-DINO, full KD, VQGAN/LPIPS, CLIP guidance, equivariance, diffusion. Enable `RUN_DINOV3=True` to train a separate DINOv3 run; the two backbones are alternatives for controlled comparison, not forced together. Enable `RUN_KD_CONTROLS=True` to run no-KD/global/ray controls; these use matched architecture and flags. `REAL_DATA=False` selects tiny synthetic tests with CNN/pyramid perceptual mode and no external weights. Keep `EXPERIMENT` and settings unchanged after disconnect. Rerun the notebook; completed stages are skipped or reused, interrupted train stages restore their saved state. Files are saved directly to mounted Drive, not to ephemeral `/content`.

## Local commands
```bash
python run.py download --out data
python run.py prepare --raw data/raw --out work --max-axis 112 --reject-border
python run.py render --root work --size 128 --samples 192 --angles 0 15 -15 90
python run.py teacher --root work --out runs/teacher.pt --epochs 10 --channels 16 --patch 48 --patches 4 --save-steps 1
python run.py cache --root work --teacher runs/teacher.pt --out work/teacher_cache
python run.py student --root work --cache work/teacher_cache --out runs/rad_full --mode full --epochs 20 --batch 1 --channels 16 --advanced --equivariance --backbone rad-dino --vqgan --vlm --save-steps 1
python run.py diffusion --root work --student runs/rad_full/best.pt --out runs/rad_diffusion --epochs 20 --batch 1 --diffusion-steps 100 --save-steps 1
python run.py evaluate --root work --checkpoint runs/rad_full/best.pt --out results/rad_full
python run.py evaluate --root work --checkpoint runs/rad_full/best.pt --diffusion-checkpoint runs/rad_diffusion/best.pt --out results/rad_diffusion
# For the alternative pretrained encoder, train in a separate directory:
python run.py student --root work --cache work/teacher_cache --out runs/dinov3_full --mode full --epochs 20 --batch 1 --channels 16 --advanced --equivariance --backbone dinov3 --vqgan --vlm --save-steps 1
# Teacher-free inference: input.npz must contain a calibrated log-attenuation `mixed` array.
python run.py infer --checkpoint runs/rad_full/best.pt --input input.npz --out results/inference
```
Use different output directories when changing model architecture, data or optimization settings. `--epochs` is total desired epochs, not additional epochs. If extending the teacher or student, rebuild dependent caches/diffusion in new directories because the teacher/student hash changes. `--no-resume` refuses to overwrite an existing run. No scheduler or AMP scaler is used in this FP32 implementation; all existing optimizer states are saved. CPU/GPU changes may alter exact reproducibility. `--stop-at-step 1` can simulate an interruption; rerun without it.

## Automatic persistence
- `latest.pt`: model state (trainable parameters, buffers; frozen pretrained weights reload from HF), optimizer(s), epoch, next batch, global step, partial epoch totals, best validation score, history, Python/NumPy/PyTorch/CUDA RNG state.
- `previous.pt`: last completed checkpoint generation, used if newest is unreadable. Atomic temp-file writes and replacement reduce partial-write risk; Google Drive synchronization is not guaranteed to be instantaneous.
- `epoch_0001.pt`, etc.: full training snapshot each completed epoch. `best.pt`: validation-selected inference checkpoint. Teacher `teacher.pt` exported at completion.
- `steps.jsonl`: loss components per step, `history.json` per epoch, `progress.json` checkpoint cursor, `validation_epoch_*.json` and `validation_views_epoch_*.json`, `validation.json`, evaluation `metrics.json`, `per_view.csv`, sample `.npz` and PNG. Logs beyond the restored cursor are trimmed to prevent duplicate steps.
- Default `--save-steps 1`: checkpoint each completed optimizer update. A crash during the update or an unfinished cloud write may replay the last uncommitted step. If Drive bandwidth/storage is limited, increase interval to 10 or 50 (replay at most the unsaved batches). Old epochs accumulate: budget Drive space. No background auto-reconnect or training while Colab is disconnected.
- Download supports HTTP Range if server honors it; completed extraction and render/cache outputs are reused. Interrupted preprocessing can be rerun (it may repeat work). Resume requires unchanged data and run configuration; a corrupt newest checkpoint falls back to previous if readable. Keep a backup of critical results.

## Evaluation and validation limits
Primary metrics: source MAE/RMSE, overlap-stratified errors, exact sum, support Dice, Brier, calibrated uncertainty coverage and risk–coverage for deterministic model. Aggregate per subject, avoid interpreting correlated views as independent patients. Compare models only under matched data, training budget and architecture; no performance gain is guaranteed. The synthetic smoke run tests software only. It does not establish clinical validity or model superiority.

## Software tests
`OMP_NUM_THREADS=2 python -m unittest discover -s tests -v`
The included `smoke_results/` contains actual CPU tests of rendering, teacher, full KD with trainable VQGAN and discriminator (pyramid test perceptual loss), diffusion, checkpoint stop/resume and inference/evaluation on six synthetic phantoms. The resumed student and uninterrupted student were exactly identical in that CPU test. RAD-DINO, DINOv3, CLIP, LPIPS/VGG weights, real dataset training, CUDA and Google Drive integration were not executed in this environment. The Hugging Face adapters use documented Transformers APIs but require runtime validation. The historical README and results are labeled `*_archive` and are not new results.
