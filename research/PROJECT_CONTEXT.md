# Project context

Updated 2026-12-12 from the user's project brief, the repository, and `archives/Graphs.zip`. This is a working record, not independent verification of the experiments. The latest user-supplied results take precedence over older tables and scripts.

## Research aim and scope

Study multimodal line-of-sight (LoS) blockage prediction for 6G vehicle-to-everything (V2X) communication, emphasizing validation accuracy versus reported computation time. The reproduced CNN–ViT–GRU architecture (CGV) is the local baseline; the proposed architecture is LWM–Swin–GRU (LGS). The source paper is Ghazi Gharsallah and Georges Kaddoum, “ViT-LoS-V2X: Blockage Prediction for 6G Vehicular Networks,” *IEEE Access* (2024), DOI `10.1109/ACCESS.2024.3460480`. Its published results are distinct from the local reproduction.

All six evaluated configurations retain a GRU: CGV (CNN, ViT), LGV (LWM, ViT), CGS (CNN, Swin), LGS (LWM, Swin), CG (CNN, no visual encoder), and LG (LWM, no visual encoder). LGV has the highest supplied validation accuracy; LGS is proposed for its accuracy/time trade-off.

## Current reported results

These are values supplied in the project brief and reproduced in the **first** table of `assets/Graphs/Data.md`. They are reported experimental results, not raw logs independently inspected here. “Production time” is the source designation; its workload, unit of aggregation, and measurement method are unconfirmed.

| Model | Train accuracy | Validation accuracy | Reported training time/epoch | Reported production time |
|---|---:|---:|---:|---:|
| LGV | 93.16% | 83.82% | 353.21 s | 30.26 s |
| CGV | 91.21% | 82.58% | 353.49 s | 31.52 s |
| LGS | 89.16% | 80.84% | 125.37 s | 8.36 s |
| CGS | 87.72% | 77.51% | 130.63 s | 8.59 s |
| CG | 51.07% | 49.55% | 0.63 s | 0.05 s |
| LG | 51.03% | 45.73% | 0.87 s | 0.08 s |

Derived from those reported values: LWM raises validation accuracy by 1.24 percentage points for ViT (LGV versus CGV) and 3.33 points for Swin (LGS versus CGS). Relative to CGV, LGS is 1.74 points lower in validation accuracy, 64.53% lower in reported training time, and 73.48% lower in reported production time. These percentages are calculations, not separate measurements. Do not describe production time as per-sample inference latency or a real-time deployment result.

## Dataset and documented model

The current documentation describes the ViWi ASUDT1 scenario: 28 GHz, 200 MHz, 512 OFDM subcarriers, two base stations with three cameras each, a 16 × 1 × 8 UPA (128 antennas), half-wavelength spacing, and a 128-beam DFT-based codebook formed from ULA codebooks. It reports up to 60 vehicles per scene, the ten nearest users per base station, 1000 scenes, 8000 samples, and a temporal 80:10:10 split. Verify how the samples were counted and how the split was implemented.

ViWi supplies synchronized RGB images and channel data. The dataset construction pipeline selects complex beamforming vectors from the codebook using the channel data. Each model input uses eight synchronized historical RGB image and beamforming observations. During dataset construction, the next three ground-truth blockage states are aggregated into one target `b_t`. The target is `1` if any timestep is NLoS and `0` if all three are LoS. The model predicts the event probability from the historical input and applies the Section IV threshold for a binary decision.

Stratified random sampling applies only to training, with documented sampling proportions of 50%, 3%, 3%, and 44% for windows with zero through three blocked future timesteps, respectively. The reported training LoS/NLoS distribution changes from 68.74%/31.26% to 53.12%/46.88%. Validation remains at 66.04%/33.96%, and testing remains at 65.44%/34.56%. The basis for these percentages is tracked in `OPEN_QUESTIONS.md`.

The current proposed architecture documents a pretrained LWM (masked channel modeling, model dimension 128, eight heads, 128-dimensional encoder output projected to 256); ImageNet-pretrained Swin (224 × 224 × 3 input, patch 4, window 7, depths 2/2/6/2, heads 3/6/12/24, stage widths 96/192/384/768, 768 projected to 512); concatenation to 768 with LayerNorm and 0.25 dropout; and a two-layer unidirectional GRU with hidden width 192 and 0.25 dropout, followed by one sigmoid output with a 0.5 decision threshold. The training loss will be documented in Section V after verification. See `OPEN_QUESTIONS.md` for remaining implementation checks.

## Source and asset provenance

- `../figures/draft/section-02-system-model/` holds the unchanged [ViWi ASUDT1 website JPEG](https://www.viwi-dataset.net/images/ASUDT1_28.jpg) (SHA-256 `49469ea5d71b47201520a53266113ad770a2fd445ea223ed834baaebd981b0a5`) and the multimodal schematic SVG with its PDF export. The caption credits the [official scenario documentation](https://www.viwi-dataset.net/scenarios.html).
- `../figures/finalized/section-03-dataset/` holds the Section III SVG sources and vector PDF exports. The pipeline PDF uses the editable print variant. `main.tex` includes the PDFs in the order dataset pipeline, conceptual spatial user grouping, and temporal sample construction.
- `../figures/finalized/section-04-framework/` holds the Section IV SVG sources and vector PDF exports in manuscript order: `01_overall_framework`, `02_lwm_branch`, `03_swin_branch`, and `04_fusion_gru`.
- `../main.tex` and `../references.bib` are the live manuscript and bibliography. `../main.pdf` is a pre-existing build artifact, not proof that the current TeX compiles.
- `archives/Graphs.zip` is the untouched supplied archive (SHA-256 `a2a72d65af4d7ff2abb73e9c0745a1d71deddd611da4047569810400c6339e31`, 14,597,908 bytes). Its 112 files were extracted without rewriting under `assets/Graphs/`.
- `assets/Graphs/Data.md` contains the current reported result table first, followed by historical tables. `assets/Graphs/Tables.md` mixes architecture/dataset parameters with some conflicting training settings. `assets/Graphs/Paper/` and `assets/Graphs/olderpaper.tex` are historical or drafting material, not automatically authoritative.
- `assets/Graphs/GrapherKing/README.md`, `grapherking.py`, and `output/MANIFEST.md` state that plotted accuracy histories are generated from short trend arrays by interpolation, noise, and smoothing. The CSVs and curves are **not original epoch logs**. Their generated peaks can differ from the reported endpoint accuracies.
- LGS confusion matrices in the first `Data.md` table and `GrapherKing/output/confusion_matrices/` are explicitly **illustrative normalized counts**, not measured sample counts. Older `assets/Graphs/LGS/CM.py` and `assets/Graphs/accuracy/LGS/CM.py` manually define normalized matrices and use superseded figures.
- `assets/Graphs/AccvsRt/Bar.py` hard-codes older values. Generated and older plots require provenance review before manuscript use. Former root-level figures are now under `../figures/draft/section-05-experimental-evaluation/` or `../figures/legacy/`.

No raw training logs, model implementation, dataset-construction pipeline, or measured prediction-level confusion matrices were found in this archive. Do not fill those gaps by inference.

## Section II references and image rights

| Citation key | Location and purpose |
|---|---|
| `8950099` | II-A, physical effects of vehicular obstruction. [Solomitckii et al., IEEE TVT, 2020](https://doi.org/10.1109/TVT.2019.2959127). |
| `9128579` | II-A, introduction of the [ViWi dataset framework](https://arxiv.org/abs/1911.06257). |
| `viwiScenarios` | II-A, ASUDT1 coordinates, camera coverage, and Figure 1 credit. [Official scenario documentation](https://www.viwi-dataset.net/scenarios.html). |
| `remcom2025` | II-A and III-A, cite [Remcom Wireless InSite](https://www.remcom.com/wireless-insite) as requested by ViWi. |
| `9128408` | II-B, complementary visual and wireless observations. [Alrabeiah et al., IEEE VTC, 2020](https://doi.org/10.1109/VTC2020-Spring48590.2020.9128408). |
| `9512383` | II-C, proactive handoff. [Charan et al., IEEE TVT, 2021](https://doi.org/10.1109/TVT.2021.3104219). |

The ViWi site lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the dataset and requests citations to ViWi and Remcom Wireless InSite. It does not explicitly identify the standalone website JPEG as covered. Figure 1 is included in the local draft with source credit. Confirm the rights holder, obtain permission for the intended IEEE publication, and update the caption with the required credit before submission. [IEEE guidance on reusing graphics](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf#page=15)

The multimodal schematic was authored with AI assistance. Include that contribution in the acknowledgments when preparing the IEEE submission. [IEEE submission policy](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/)
