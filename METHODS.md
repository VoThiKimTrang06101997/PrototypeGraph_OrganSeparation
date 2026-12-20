# Research proposal crosswalk

The PDF describes candidate methods and comparisons. This project implements them as selectable experiments. It does not assume every candidate improves the final model. F and KD comparisons have separate controls so the contribution of one component can be tested without all optional modules.

## Data generation and training stages

| Proposal element | Code and experiment | Observable evidence or qualification |
| --- | --- | --- |
| S0, additive attenuation | multi_data.py and upstream geometry.py | HU conversion with water coefficient 0.02/mm, exclusive masks, centered RAS grid, sampled cone/parallel projection or optional Siddon, independently projected total and sum tolerance |
| S1, training CT | multi_train.py and multi_components.OrganHead | A supervised 3D encoder learns per-source linear adapters with foreground-weighted CE and Dice. The adapter is applied after the linear ray integral to reduce memory. |
| S2, deterministic baselines | B0, B1, sum_only, mask_only, robust_total | Direct regression, exact softmax allocation, total-only negative control, normalized support probabilities, bounded correction of the measured sum |
| S3, prototypes | B2, B3_M2, B3_M4, B3_M8, B4 | Family and organ queries, part vectors, spherical k-means on sampled training patches, weighted EMA, underuse recovery, compactness, balance and margin diversity. M changes the parameter count. |
| S3, contrast | multi_objectives.py | Same-label multiple positives for semantics and same-source detector identity under intensity perturbation. Exclude the same ray from negatives. ProtoNCE also excludes co-visible sources from the negative set. Residual never supplies an anatomical hard negative. |
| S3, relations | B5, random_edges, matched_mlp, matched_cnn | Directed attention from learned features, pooled support mass, centroids, distance, depth and IoU. Distinct contact and depth targets use training CT. The MLP removes neighbor mixing. The CNN and MLP controls approximate the B7 parameter budget to the nearest hidden channel. |
| S4, filters | F0 to F4 in multi_components.Bands | Fixed Haar or learnable Haar-initialized kernels. F2 gates are shared across organs. F3 and F4 predict spatial gates from image, prototypes and updated organ queries. Gate TV and entropy are logged. |
| S5, CT-to-projection transfer | multi_objectives.distill and multi_train.cache_teacher | Per-source, per-ray supervision on a quarter-resolution detector. Each source numerator integrates adapted features weighted by attenuation and its own mask. Divide by that source's mass, drop tiny rays and ignore invalid labels. |
| S6, support and absence | B6 | Row and column context, support BCE and Dice, organ-presence BCE, conditional allocation, soft null probability and optional hard exclusion only for verified absence |
| S6, uncertainty | B7 and multi_calibration.py | Heteroscedastic Gaussian layer NLL, validation-derived multiplicative SD per class, nominal 95% coverage, standardized error, correlation, Brier, support and presence AUROC/AUPRC, sensitivity, specificity, ECE, risk versus coverage and validation-based abstention |
| S6, projection codec | B8 and B9 | Image-domain encoder, continuous versus hybrid VQ representations. The source codec has separate dictionaries and a shared decoder. Commitment, codebook, reconstruction, hinge adversarial and learned discriminator feature losses. LPIPS available separately. |
| S6, prompt conditioning | B10_text and B10_point | CLIP prompt embeddings, relative patch similarity and learned queries. Points and boxes are simulated only during training. External user cues can be evaluated against the same held-out views with the prompt-study command. |
| S6, generation | B11, latent, diffusion | B11 freezes B9 so it can encode true source fractions in the VQ space. The main latent experiment conditions on the frozen full student. A separate velocity model refines source fractions. Reverse DDIM, nonnegative projection and a bounded convex blend preserve the measured total. |
| S6, detector geometry | B12_eq, deform, geometry | Affine and reflection equivariance for outputs and descriptors. Optional local augmentation has smoothness and Jacobian-folding penalties. Normalized planar DLT with SVD and RANSAC is a separate calibration test. |
| S6, multi-view geometry | B12_mv | Known poses of one training scan supervise differentiable cross-projection of a coarse predicted volume and within-scan feature consistency. Only one projection is needed at deployment. |
| S6, frequency control | B13 | Organ-conditioned learned filter on top of B7. The full filter ladder isolates the filtering and transfer effects. |
| S7, held-out analysis | multi_eval.py, multi_calibration.py, multi_benchmark.py | Group bootstrap, per-label and aggregated tri-organ errors, held-out poses, scanner domain strata if provided, perturbations, external CT, resource profiling and independent-seed ensemble |
| Inference figures | multi_visual.py | Relative spatial weights, part assignments, CLIP similarity, VQ reconstructions and indices, denoising trajectories, support contours, LL/LH/HL/HH gates, graph, selected output, layer SD and abstention arrays |

## Controlled ladders

| Run | Change under test |
| --- | --- |
| F0 | B7 + fixed KD2 protocol, no band branch |
| F1 | Fixed Haar features averaged over four subbands |
| F2 | Learnable filters with a spatial gate shared by organs |
| F3 | Prototype and graph conditioned spatial gate |
| F4 | F3 plus ray-weighted FilterKD |
| KD0 | Same F3-style student without a teacher |
| KD1 | Pooled supervised CT features |
| KD2 | Per-organ ray KD in place of pooled transfer |
| KD3 | KD2 plus soft organ fraction KL over complete, positive rays |
| KD4 | KD3 plus teacher part-assignment KL weighted by per-source fraction |
| KD5 | KD4 plus source-aligned contrastive representation distillation |
| KD6 | KD5 plus pooled affinity, 3D contact and projected depth |
| KD7_cwd | KD6 plus channel-wise spatial KL |
| KD7_mgd | KD6 plus masked feature reconstruction |
| KD7_vq | KD6 plus hybrid projection and source codecs |

The KD group is scaled against the main objective using bounded gradient-norm ratios when balance_kd is enabled. In the full model, curriculum coefficients increase with epoch fraction. Comparisons outside the progressive curriculum use their configured terms from the start. All runs have independent checkpoints. Use the experiment plan for exact flags and aliases.

## Interpretation and external requirements

- Layer MAE and RMSE use line-integral units. PSNR and local SSIM use a fixed display transform of 1 minus exp of negative attenuation and a unit peak. For B0, negative predictions count as raw regression errors. Conservation alone says nothing about assignment quality.
- Count named overlaps before adding the residual. The all-label model reports exact 0, 1, 2, 3 and 4+ bins per label. The tri-organ summary requires all heart, lobe and liver source labels to be evaluable. In this projection the unresolved contribution includes every other source. Evaluate proposal4 independently when the four-output model itself is the hypothesis.
- In calibration, support and presence metrics use 100 bins, with AUROC and area under the stepwise precision-recall curve approximated from binned counts. SD scaling uses valid body pixels. The rejection threshold uses a systematic validation sample. Risk curves pool pixels. Missing calibration support triggers abstention. Nominal intervals are not clinical guarantees.
- Compare paired group deltas and their bootstrap intervals. Repeated angles from one scan share one group. An absence of independent patients, a small number of groups or an empty overlap bin limits interpretation. A null interval is left blank when fewer than two groups contribute.
- Use the separate renderer option with `python -m pip install --no-deps diffdrr==0.6.1` in a matching PyTorch environment. Siddon renders channel by channel and is slower than the default sparse midpoint implementation. The upstream DeepDRR preview requires its own compatible CUDA installation and a user-supplied CT. It is excluded from exact additive label generation.
- The default 3D teacher trains on supplied masks. Optional TotalFM-style semantic features must be supplied as projected, training-only pooled vectors in the configured channel order. There is no bundled TotalFM checkpoint, automatic acquisition of restricted weights, or claim that pooled vectors replace dense ray supervision.
- The optional LPIPS branch needs the lpips package and its VGG weights. Pretrained RAD-DINO and CLIP use Hugging Face. ConvNeXt-Tiny trains from scratch. DINOv3 requires the user's approved model access. No weight or patient dataset is included.
- The same-view loss is an implementation of the proposal's equivariance idea. It does not claim to replicate an unrelated paper's entire architecture. Planar calibration cannot substitute for volumetric projection. The optional coarse volume branch is auxiliary.
- For CT-ORG use label 1 for liver and 3 for lungs. For AMOS22 CT the adapter considers labels 1 through 14 shared by the model and skips the ambiguous prostate/uterus category. It ignores unrepresented labels as separate targets and collects the remainder as one unresolved group. Confirm the input uses these conventions. Do not supply MR images. Separate held-out cohort selection and permission to use external data are the researcher's responsibility.
- Resource profiles use a batch of one and two warm-ups before five timed forwards. FLOPs count only recognized profiler operators. Peak CUDA allocation and training time exclude portions of the pipeline such as dataset staging. Set profile_sizes to the resolutions appropriate for your device.

## Data and model references

- [TotalSegmentator small v2.0.1](https://doi.org/10.5281/zenodo.10047263), [full v2.0.1](https://doi.org/10.5281/zenodo.10047292), [v3](https://doi.org/10.5281/zenodo.22688904) and [mask reference](https://github.com/wasserth/TotalSegmentator)
- [CT-ORG](https://www.cancerimagingarchive.net/collection/ct-org/) and [AMOS22](https://amos22.grand-challenge.org/)
- [RAD-DINO](https://huggingface.co/microsoft/rad-dino), [DINOv3](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
- [DiffDRR](https://github.com/eigenvivek/DiffDRR) and [DeepDRR](https://github.com/arcadelab/deepdrr)

