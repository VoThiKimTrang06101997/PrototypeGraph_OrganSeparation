# ProtoGraph-OrganSep — Research implementation

Single-view four-source CT-derived log-attenuation separation: heart, lungs, liver, residual. Based on the supplied 27-page research proposal, especially Sections III–VII and Table XII. This implementation extends the user's original ZIP, retaining the legacy student for inference. It is not a validated clinical model or a claim that all manuscript experiments are complete.

## Data and environment
- TotalSegmentator Small v2.0.1: https://doi.org/10.5281/zenodo.10047263 (102 studies before screening, ~3.2 GB). Direct ZIP: https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip?download=1
- Existing masks, no new manual annotations. Automated occupancy and border screening are proxies for full coverage, not proof. Inspect `coverage_audit.json`/preprocessing reports and sampled cases before training. A CSV `subject,patient` mapping supplied through `--patient-map` is needed to establish patient-disjoint grouping when a patient has multiple scans. Without it, splits are scan-disjoint only.
- CT-ORG: https://www.cancerimagingarchive.net/collection/ct-org/ ; evaluate lung/liver and aggregate unresolved heart+residual only. AMOS22: https://amos22.grand-challenge.org/ ; CT-only manifest, liver and combined remainder. Do not score unannotated organs as zero targets.
- Python 3.10+, compatible torch/torchvision CUDA installation. Install `requirements.txt`; on Colab keep the preinstalled torch pair. Pretrained weights: https://huggingface.co/microsoft/rad-dino ; https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m ; https://huggingface.co/openai/clip-vit-base-patch32 . DINOv3 may require accepted terms and HF_TOKEN. Frozen pretrained weights reload from persistent HF cache; no silent random fallback. LPIPS needs VGG weights.

## Manuscript-to-code map
| Research component | Implementation |
| --- | --- |
| C1 additive DRR benchmark | data.py / geometry.py: HU conversion, disjoint masks, cone/parallel ray integration, source sum checks, attenuation-weighted depth/contact, optional DiffDRR Siddon adapter |
| C2 spatial teacher and KD | models.py / geometry.py / losses.py: trained compact 3D teacher, per-organ Wk adapter, same-ray weighted feature projection, global/ray/semantic/prototype/contrastive/graph/filter KD, independent CWD and MGD controls |
| C3 prototypes and frequency | research.py: spherical K-means, train-only soft EMA bank, occupancy/empty-cluster handling, multi-positive InfoNCE, ProtoNCE, source-safe hard negatives, LL/LH/HL/HH and F0–F4 modes |
| Organ graph and allocation | research.py / models.py: image-specific predicted support, centroid, area, depth, edge-conditioned message passing, projected overlap and 3D contact supervision, coordinate attention and exact-sum nonnegative decoding |
| Geometry | research.py / geometry.py: detector-plane flip/rotation/scale/translation with valid support, representation and layer consistency; normalized DLT/SVD/RANSAC auxiliary geometry, not the inverse ray operator |
| Visual features | models.py / extensions.py: U-Net-like CNN, compact randomly initialized ConvNeXt-style comparator, frozen RAD-DINO/DINOv3, continuous/quantized VQGAN + GAN/LPIPS, gated fusion, source-specific adapters |
| Optional methods | CLIP patch/text guidance, detector point/region prompts, latent DDPM refinement, same-subject multi-view loss through coarse latent source volume (not validated CT reconstruction) |
| Evaluation | metrics.py / protocol.py: organ and overlap MAE/RMSE, boundary/fraction error, Dice, PSNR/SSIM on fixed intensity conversion, AUROC/AUPRC, sensitivity/specificity, Brier/ECE, Gaussian NLL, coverage/risk, patient bootstrap CIs, held-out views/noise/geometry, resources, external valid-label evaluation |
| Persistence | checkpoint.py / run.py: model/optimizer/discriminator/bank/RNG and cursor, content hashes, atomic latest/previous/epoch snapshots, progress bars, metrics and image exports |

## Run order (local)
```bash
python run.py download --out data
python run.py prepare --raw data/raw --out work --max-axis 112 --reject-border
python run.py render --root work --size 128 --samples 192 --angles 0 15 -15 90
python run.py teacher --root work --out runs/teacher.pt --epochs 10 --channels 16 --organ-adapters --save-steps 1
python run.py cache --root work --teacher runs/teacher.pt --out work/teacher_cache
python run.py student --root work --cache work/teacher_cache --out runs/full_rad-dino --mode full --filter-mode F4 --advanced --equivariance --prompt --multiview --backbone rad-dino --vqgan --vlm --epochs 20 --batch 1 --save-steps 1
python run.py diffusion --root work --student runs/full_rad-dino/best.pt --out runs/full_rad-dino_diffusion --epochs 20 --batch 1 --save-steps 1
python run.py evaluate --root work --checkpoint runs/full_rad-dino/best.pt --out results/full_rad-dino --split val
python run.py evaluate --root work --checkpoint runs/full_rad-dino/best.pt --diffusion-checkpoint runs/full_rad-dino_diffusion/best.pt --out results/diffusion --split val
```
Use validation for model selection; run `--split test` and robustness/external after locking the model. `python run.py COMMAND --help` lists flags. External command example: `python run.py external --dataset ct-org --raw /path/to/ctorg --checkpoint runs/full_rad-dino/best.pt --out results/ctorg`. AMOS22 requires `--manifest` JSON (inspect `organsep/protocol.py` for format). `python run.py resources --checkpoint ... --out ...` measures runtime and approximate supported-operation FLOPs. `python run.py geometry-fit --points ... --out ...` takes paired 2D coordinates; see protocol.py. DiffDRR is optional (`pip install diffdrr`, `--backend diffdrr` with a fresh dataset directory). `deepdrr_preview.py --help` is a separate realistic simulation preview, not exact additive ground truth. Neither external renderer was executed here.

## Controlled experiments
```bash
python experiments.py --root work --cache work/teacher_cache --runs ablations --results ablation_results --groups kd filters backbones components --plan-only
# Remove --plan-only to execute; use --select KD0 KD1 KD2 to begin, or choose a group.
```
KD0 no teacher; KD1 global; KD2 dense ray; KD3 + semantic; KD4 + prototype; KD5 + CRD; KD6 + graph; KD7 independent CWD/MGD extensions. Full uses KD6+F4; extra KD losses are separate controls. F0 none, F1 uniform fixed Haar DWT, F2 learned dynamic bank/shared weights, F3 graph/prototype-conditioned gates, F4 + FilterKD. Matrix includes backbone, single/multiple prototypes, random graph, continuous/quantized, prompts/text, diffusion, equivariance and multi-view ablations. Use `--run-diffusion` for diffusion in matrix. Different architectures have different parameter counts; report resources and do not claim exact capacity matching. Backbone group includes both pretrained encoders (DINOv3 access required). Component text control needs CLIP. Runs are separate and resumable. Default notebook runs only full model and diffusion; switch on extra groups explicitly.

## Resume and inference
Keep the same settings, dataset, model and output directory. Rerun notebook after reconnecting/mounting same Drive. `latest.pt` includes next batch, optimizer(s), model/buffers, RNG and history; `previous.pt` is fallback; epoch snapshots and `best.pt` are also retained. Save every optimizer step by default (`--save-steps 1`). Drive latency/storage can be expensive: use 10/50 if necessary. Only committed steps are guaranteed; a failed cloud write may cause replay. No background training or auto-reconnect. Logs and cached samples are reused with content fingerprint. FP32, no AMP scaler/scheduler. Old architecture checkpoints can be loaded for inference; `--init-checkpoint old/best.pt` starts a new run with matching tensor weights only, not old optimizer state. New architecture requires new output directory. Do not mix experiments or data changes in the same directory.

`python run.py infer --checkpoint runs/full_rad-dino/best.pt --input input.npz --out results/inference` accepts calibrated nonnegative log-attenuation (`mixed`) not arbitrary PNG X-ray brightness. The model receives only a 2D image. `evaluate` exports eight-panel images and GT/prediction/absolute-error grid, NPZ, per-view CSV, metrics and patient bootstrap. Diffusion results distinguish uncalibrated base-student uncertainty from source estimates. No guarantee diffusion improves fidelity.

## Verification and remaining limitations
`python -m unittest discover -s tests -v`: 14 passed on CPU. `smoke_results` contains a six-phantom synthetic test (16x16, one epoch), teacher/student/diffusion stop-resume, student inference and evaluation outputs. Student interrupted vs continuous run matched state exactly (max difference 0) and training history; newest teacher adapters/ConvNeXt were separately unit tested. Diffusion metrics and NPZ saved before plot generation timed out. Legacy smoke results are archived, not new results. Real NIfTI dataset training, pretrained downloads, CUDA/Drive, full ablation training, DiffDRR/DeepDRR and external/robustness runs remain unverified end-to-end. CARL-style detector consistency is an adaptation, not the original registration network. Graph contact/depth are approximations; coarse latent multi-view is auxiliary, not calibrated reconstruction. Compact ConvNeXt-style model is not canonical pretrained ConvNeXt. No TotalFM pretrained teacher. No clinical validation or demonstrated performance improvement. Check assumptions, licenses, patient grouping and coverage, and inspect outputs before drawing conclusions.
