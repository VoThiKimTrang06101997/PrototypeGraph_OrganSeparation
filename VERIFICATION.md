# Verification notes

The integration target was the master checkout at `caf98b5c45cd94cd1b864c586d49ef959af66b9d`. All upstream tracked files remained unchanged.

| Check | Local observation |
| --- | --- |
| Upstream and extension unit tests | 18 passed on CPU, including the original 14 |
| Independently generated NIfTI volumes | Seven synthetic scans, all 117 names, with a deliberately missing file, an empty mask, a cropped structure and a repeated patient group |
| Data guard | A seven-scan directory was rejected for an expected 102. Strict mask mode detected the missing file. The partial mode recorded its status |
| Input types | Directory, ZIP and repeated ZIP preparation passed |
| Rendering | Channel-wise agreement against the original line integrator was tested on two geometries and three angles |
| Recovery | Teacher, student and diffusion resumed after one step. A baseline with a deliberately corrupted latest snapshot recovered from the previous checkpoint and matched uninterrupted final weights on CPU |
| Model dimensions | 118 output channels and 19 output channels including residual. Forward/backward and the residual refiner also ran with 118 channels at 256 × 256 on random inputs |
| Offline experiments | Training, selection, comparison, nine extra CNN-based controls, known and withheld angles, single-view plots and arrays completed on synthetic data |
| Optional model adapters | Local toy DINOv2 and CLIP configurations exercised adapter shapes and checkpoint restoration without production weights |
| Notebook | Compiled and validated. Exercised the notebook sequence with a local repository, mocked Drive mounting, synthetic inputs and short CPU settings |

No TotalSegmentator weights were trained here. Actual Google Drive I/O, Colab GPU behavior, production pretrained model downloads and real-world generalization require separate verification. The tests establish execution paths. They provide no evidence of clinical accuracy or improvement over a baseline.
