# PrototypeGraph · MultiOrgan117 research implementation

This extension follows the organ separation proposal in Research Proposal_Organ(2).pdf. The main task predicts continuous additive source layers from a single simulated log-attenuation projection. The experiment compares alternatives on separate training runs. It makes no performance claim on patient radiographs.

## Start in Google Colab

Open `PrototypeGraph_MultiOrgan117_Research_EN.ipynb`, choose a GPU runtime and run the notebook in order. It mounts Drive, checks out the pinned repository, installs the 17 Python files embedded in the notebook and verifies their hashes. If GitHub checkout fails, the notebook carries the eight required original files at the same revision. No ZIP upload is required.

| Setting | Default and effect |
| --- | --- |
| Input | `/content/drive/MyDrive/PrototypeGraph_OrganSeperation/Dataset/Totalsegmentator_dataset_small_v201` or its ZIP |
| Durable run | `/content/drive/MyDrive/PrototypeGraph_OrganSeperation/MultiOrgan117_Research/proposal01_small_all117_s42/` |
| Temporary cache | `/content/dataset/TotalSegmentator/` |
| PRESET | `all117` keeps 117 anatomical labels and one residual. `proposal4` groups the five lung lobes and trains heart, lungs, liver and residual. `core18` is a smaller comparison. |
| RELEASE | `small` expects 102 CT scans. `full` expects 1,228 scans. `v3` expects 1,939. Use a matching extracted release or ZIP with the same per-organ mask layout. |
| SUITE | `all` requests every ungated comparison. `primary` adds only B0, B1 and B7. `none` runs the main student and two denoisers. Other choices run one experimental family. |
| Pretrained weights | RAD-DINO and CLIP are enabled. Allow access to Hugging Face or use CNN with CLIP off under a new run tag. DINOv3 requires separate approval and a Colab secret named HF_TOKEN. |
| Schedule | Teacher 10 epochs, student 20, each generative branch 15. The schedule is editable and has not been optimized on the user's CT data. |
| Storage | The default updates a rolling checkpoint on every batch, with a backup, complete epoch snapshots, best weights and a step log. Set ARCHIVE_EVERY_STEP to true to retain separate batch snapshots. Check available Drive space first. |

The all-suite sweep can require dozens of independent training runs. The main model, its comparisons against two denoisers and automatic inference run before the extended sweep. Switching only the suite later reuses completed stages. For changes to source, release, representation, training hyperparameters or initialization, choose a new run tag. The earlier MultiOrgan117 weights are incompatible.

## Add to the source repository

Base repository [PrototypeGraph_OrganSeparation](https://github.com/VoThiKimTrang06101997/PrototypeGraph_OrganSeparation) at commit `caf98b5c45cd94cd1b864c586d49ef959af66b9d`.

Place the contents of the ZIP at the repository root, keeping the directories. The original `run.py` and its modules stay unchanged. If an earlier MultiOrgan117 extension is present, keep a separate copy of any local edits. The entry point for this implementation is `run_multi.py`. The file `CHANGESET.csv` distinguishes new modules from files replacing the previous extension. Use Python 3.11 or later with a matching PyTorch and torchvision installation.

```bash
python -m pip install -r requirements_multi.txt
python -m unittest discover -s tests -p "test_multi*.py" -v
python run_multi.py plan --config multi_config.example.json
python run_multi.py all --config multi_config.example.json
python run_multi.py robustness --config multi_config.example.json
```

Edit the paths in the JSON before a local run. The example reproduces the notebook's experiment settings. `all` runs the data audit, rendering, teacher, training-only teacher cache, student, denoisers, selection, calibration, inference, testing and requested comparisons. Each stage can also run separately.

```bash
python run_multi.py student --config multi_config.example.json --variant F4
python run_multi.py test --config multi_config.example.json --variant F4
python run_multi.py infer --config multi_config.example.json --split val --index 0
python run_multi.py infer --config multi_config.example.json --input mixed.npz --prompts prompt.example.json
python run_multi.py profile --config multi_config.example.json --variant full
```

For training interruption drills use `--stop-after 2` on a new training stage, then repeat that stage without the flag. Keep a single writer per run. The journal saves models, buffers, optimizer states, discriminator, random states and the next batch cursor. It can fall back to the previous readable generation. Replayed batches can differ on nondeterministic GPU kernels. Auto-resume starts when you rerun a stage, it cannot keep an expired Colab VM running.

## Data contract and safeguards

Each subject directory needs `ct.nii.gz` and `segmentations/<name>.nii.gz`. See `labels_117.csv` for the internal channel order. The numeric IDs of third-party label volumes can differ. Input checks include file counts, subject duplication, CT-mask alignment, finite data, masks lost on resampling, foreground conflicts, field-of-view borders and disabled training classes. Resolve incomplete transfers before training. For intentionally partial annotations only, set strict_masks to false and examine coverage.

- Use a de-identified `subject,patient` table covering every scan, including repeat exams. Without this table reports are scan-grouped. The approximately 70/15/15 split assigns all views of a group together. A subset of validation groups is reserved for calibration when possible.
- A missing or empty mask is unknown. A separate `subject,label` file can certify independent absence. Strict inventory mode still requires files. Default supervision keeps the visible portion of a border structure. Set restrict_border to true for the sensitivity analysis.
- Exclusive voxel attribution gives embedded substructures priority. The residual collects attenuation in the remainder after mask attribution. Check removed voxel counts before drawing conclusions about small structures or overlapping masks.
- The full source protocol and source file hashes are recorded in `protocol.json`. ZIP inventory uses sizes and CRCs. Extracted-directory identity uses file size and modification time. Cached volumes, projections and teacher maps are validated by file hashes. Input changes require a fresh run.
- The calibrated external projection NPZ must hold a finite nonnegative `mixed` array of shape H × W or 1 × H × W. Ordinary display PNGs have no guaranteed physical units. For inference with an existing run, the manifest, frozen-weight revisions, selected model and parent checkpoints must be available.
- Ordinary held-out inference never receives reference masks, CT volumes or target fractions. Manually supplied hints are a separate condition. Diagnostic plots may use reference images after prediction.

## Where to find evidence

| Result folder or file | Interpretation |
| --- | --- |
| results/inventory.json, coverage.csv, label_counts.csv | Per-scan data audit and actual observed anatomy |
| results/numerical_audit.json | CPU agreement, units, water phantom and detector orientation |
| results/experiment_plan.csv | Requested configurations, active components and duplicate aliases |
| checkpoints/<method>/steps.jsonl and history.json | Per-step losses, time and epoch validation history |
| results/selection.json | Choice using only validation foreground, overall and overlap errors |
| results/<method>/<split>/ | View, group and per-label metrics, available overlap bins and bootstrap intervals |
| results/comparison.csv | Paired differences against the main student. Negative differences favor the alternative. The compute columns describe the individual training stage. Generative runs also depend on their parent student. |
| results/calibration/<method>/ | Validation scale factors, support reliability, presence scores, retained risk and prediction intervals |
| results/inference/ | All channels, per-part spatial maps, code indices, graph, frequency gates, raw and selected layers, and both denoising traces |
| results/robustness.csv | Simulated exposure, detector noise, scatter, crop, pose and energy changes |
| results/external.csv | Shared annotated organs and aggregate unresolved attenuation when an external cohort is supplied |

A small sum error checks arithmetic. Layer errors, calibration, boundary leakage and robustness determine whether the technique is useful. Missing metrics are intentionally left blank when no eligible cases or no positive/negative pairs exist. A validation-selected refiner may be rejected. See METHODS.md for the method map and individual controls.

