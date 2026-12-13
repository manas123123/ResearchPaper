# Open questions and observed discrepancies

Updated 2026-12-12. These items require a source, implementation check, or user decision. File/line references point to the initial inspected versions. Do not resolve by guessing. Existing Sections II and V–VII are known stale placeholders; observations there are recorded to prevent accidental reuse.

## Experimental evidence and terminology

1. **Time measurements:** What exact workload, hardware, repetitions, and aggregation define the reported “training time/epoch” and “production time”? The Abstract in `../main.tex:83` calls the latter “inference execution time,” but the supplied results only call it production time. No per-sample latency or deployment evidence was found.
2. **Result provenance:** Can the colleague supply original result records, epoch histories, split definitions, and prediction-level outputs? `assets/Graphs/GrapherKing/README.md` and `output/MANIFEST.md` identify the curves as generated from control points. The LGS matrices in `assets/Graphs/Data.md` are marked illustrative. Root-level accuracy/loss figures in the repository need provenance before use.
3. **Old results:** `../main.tex:875-876` gives 94.72/84.86 for the baseline and 86/70 for the proposal, conflicting with the current reproduced CGV 91.21/82.58 and LGS 89.16/80.84. `assets/Graphs/Data.md` contains older tables, and `assets/Graphs/AccvsRt/Bar.py` hard-codes older figures. The 94.72/84.86 row in a historical archive table appears to describe the published baseline and must not be labeled as the reproduced result.
4. **Unsupported evaluations:** `../main.tex:881-896` has an unseen-scenario claim with missing data; `../main.tex:902-932` treats a confusion matrix and unseen-scenario behavior as measured. Verify the source of `../BestCM (1).png` and remove or substantiate those claims during the approved rewrite. No measured test accuracy, recall, or unseen-scenario result was supplied.

## Dataset and mathematical model

5. **Sample construction and split:** Section III now records the approved temporal 80:10:10 split and reported 8000 samples. Verify the sample count and split boundaries against the data-generation code, including whether historical or target timesteps overlap across splits.
6. **Class distribution:** Section III now uses the approved percentages. Verify whether these were computed from individual timesteps or aggregated binary labels, and obtain the underlying counts. Confirm whether 50%/3%/3%/44% are sampling rates, targets, or realized shares. If 50% were the realized share of zero-blockage windows and both percentages used the same windows, the aggregated LoS share would be 50%, so the reported 53.12% requires clarification.
7. **Prediction target across sections:** Sections III and IV now use `b_t` for the aggregated target and `hat{b}_t` for its predicted probability. Reconcile the stale Section V references to predicting future states and a time-distributed output head.
8. **Beam and channel calculation:** Verify the beam-selection rule across 512 OFDM subcarriers and how selected complex beamforming vectors are formed. Sections II and III duplicate the beamforming equations. Section II's `|y|^2` includes noise, whereas Section III's beam score is noiseless. Review their relationship and placement in Section II, along with the transmit-symbol or normalization assumption.
9. **Spatial grouping:** Verify beam-angle mapping and neighboring-sector grouping described in `../main.tex:330-334`, including whether they were performed in the implementation.

## Architecture and training

10. **LWM implementation:** Verify how complex beamforming vectors are tokenized and pooled, and which pretrained checkpoint was used. Section IV intentionally omits encoder depth and element length. The archived values are unverified if mentioned elsewhere.
11. **Conflicting architecture:** Section IV specifies 256 wireless + 512 visual = 768 fusion, a unidirectional GRU with two layers and hidden size 192, and one event probability. Stale Section V describes 512 + 512 = 1024, three GRU layers with hidden size 256, and an ambiguous two-class head. Stale text also gives Swin stage 3 five blocks, versus six in Section IV. Verify and reconcile these in the Section V review.
12. **Dropout, loss, and training settings:** Section IV documents 0.25 dropout for fusion and the GRU and reserves the loss for Section V. Stale Section V lists 0.6 dropout and Focal Loss with conflicting gamma values of 2.0 and 2.5. `assets/Graphs/Paper/4_Section_IV_Complete.md` uses Focal Loss gamma 3.0 plus label smoothing, and `assets/Graphs/Tables.md` gives conflicting optimizer settings. Verify the actual loss and training configuration for Section V.
13. **Architecture figures:** Section IV has four caption-only placeholders. The archive's `Images/*.txt` contains figure descriptions. Review the figure assets and placement separately.

## Manuscript and build

14. **Structure/title:** `../main.tex:60` still uses the original paper's title. Section II's heading contains a red duplicate phrase at `:155`. The current Section V combines experimental setup and results (`:564-913`), while Section VI is “Numerical Analysis” (`:918`), unlike the intended outline. Rewrite only as sections are approved.
15. **Cross-references and bibliography:** A static scan found 23 citation keys, all present in `../references.bib`; this does not validate the references themselves. `../main.tex:861` references undefined `fig:proposed_results` (the nearby label is `fig:our_results`). Review other labels and citations during manuscript edits.
16. **Compilation and local metadata:** `latexmk` cannot start because MiKTeX cannot find Perl. A direct `pdflatex` build on 2026-12-12 stopped at `../main.tex:171`: `\mathbb` is undefined with the current preamble (`amsmath` is loaded, but no symbol package defining `\mathbb`). `../main.tex:615` also contains `\begin{tabNle}`, apparently a malformed `table` environment, which compilation has not reached. Build output was directed to `../.research/build/`; the existing root PDF was not regenerated. The `.research/project.json` venue is `neurips` although `main.tex` uses `IEEEtran`, and `.research/brief.md` remains a generic placeholder. Confirm intended tool metadata when relevant.

The archive contains research notes and graph generators, not the model-training or dataset-construction implementation needed to verify these points.
