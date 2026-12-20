# Verification record

The release was checked locally against the pinned Git revision. Every measurement in this record describes software behavior on synthetic data. No CT scans, real patient results, access tokens or learned checkpoints are inside the distribution.

| Check | Outcome |
| --- | --- |
| Repository test discovery | 25 tests passed on CPU, including 11 MultiOrgan117 tests and 14 existing repository tests |
| Notebook structure | 51 cells validated with nbformat. All code cells compiled. All 17 embedded Python files matched the ZIP byte for byte. |
| Git fallback | A simulated checkout error restored the pinned eight-file dependency snapshot. The CLI and the full module set imported successfully. |
| 117-label local notebook run | All cells ran with Drive mocked, a local Git clone, seven artificial NIfTI scans, a 32-pixel detector, one epoch per stage and a CNN. Includes teacher, cache, full student, both denoisers, selection, calibration, inference, standard and unseen angles, a subset of ablations, robustness and small CPU profiling. |
| Four-channel local notebook run | Same harness using the merged-lung preset. Extra controls included B10_point, matched MLP, matched CNN, B9 and B11. |
| Recovery | Interrupted and resumed teacher, student, fraction residual diffusion and latent diffusion. Compared every baseline model tensor after a deliberately corrupted latest checkpoint and fallback to the preceding checkpoint. |
| Full resolution single step | 118-channel CNN, 256 × 256, batch size 1, synthetic sparse targets with paired view and mock teacher signals. Forward and backward completed with finite parameter gradients. |
| Numerical projection | Per-source ray numerator agreement with separately integrated masked fields. Monochromatic water phantom and detector orientation checked. DiffDRR 0.6.1 returned 0.4 for the 20 mm central water ray with finite gradients. |
| Method controls | Exercised forward, loss and backward of the non-pretrained CNN variants with synthetic supervision. Checked same-ray negatives, missing masks, disabled classes, four-channel grouping, known absence, prompts, topology and analytic metric cases. |
| Optional branches | ConvNeXt forward and backward. Offline randomly initialized tiny DINOv2, DINOv3 and CLIP models for adapter interfaces. Synthetic external CT labels for CT-ORG and AMOS22. Paired prompted evaluation for full and B10_point. |

## Limits

No live Google Drive mount, Colab GPU, official CT cohort, production model weights, real external cohort, user-acquired TotalFM embedding, DeepDRR CUDA preview or LPIPS network was used. The full multi-session sweep was not trained to convergence. Reliability, model selection, risk and overlap outputs on fixtures validate the software workflow only. Verify cohort identity, frame coverage, calibration support, overlap counts and performance on independently held-out patients before using the results in research.

To repeat the local tests from a working checkout, run `python -m unittest discover -s tests -v`. Use `python -m unittest discover -s tests -p "test_multi*.py" -v` for extension-only discovery.

