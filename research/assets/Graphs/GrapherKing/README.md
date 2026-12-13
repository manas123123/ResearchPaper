# GrapherKing

`grapherking.py` reads **only the first Markdown table** in `../Data.md` and
generates all per-model and combined accuracy/runtime figures in one run.

Run it from the repository root:

```powershell
python Graphs\GrapherKing\grapherking.py
```

Generated files are written to `Graphs/GrapherKing/output/` so the older
figures in `Graphs/accuracy/` and `Graphs/AccvsRt/` are not overwritten.

After generating the curves, the script updates these columns in the first
`Data.md` table with the actual maxima found in the generated curves:

```text
Generated Training Peak | Generated Validation Peak
```

No later table or other section of `Data.md` is modified.

The output contains:

- one training, validation, and combined accuracy plot per model;
- a CSV containing each generated curve;
- combined training and validation plots;
- final-accuracy and runtime comparison bar charts;
- validation-accuracy-versus-runtime plots; and
- confusion matrices when matrix data is available.

## Confusion-matrix columns

Confusion matrices cannot be recovered from accuracy alone. Add any of these
optional columns to the **first** `Data.md` table when the verified values are
available:

```text
Training CM | Validation CM | Test CM
```

Each value uses the standard binary-classification layout:

```text
[[TN, FP], [FN, TP]]
```

Counts such as `[[620, 40], [55, 285]]` and row-normalized values such as
`[[0.94, 0.06], [0.16, 0.84]]` are both accepted. Use `-` for a missing matrix.

For training and validation matrices, GrapherKing verifies that the calculated
matrix accuracy matches the corresponding accuracy in `Data.md`. A normalized
matrix is checked using the mean of its diagonal class recalls. Generation
stops with an error if the values disagree. Rows marked `PLACEHOLDER` or
`ILLUSTRATIVE` in `CM Status` receive a visible non-experimental-data watermark.

A matrix whose four decimal values sum to `1.0` is treated as joint sample
proportions; its ordinary accuracy is the diagonal sum. GrapherKing displays
those cells as percentages of all samples. This format can represent class
imbalance without inventing an arbitrary sample count.

Illustrative integer matrices may be normalized to an explicitly stated sample
total for presentation layout testing. Such counts are not observed samples and
must retain an `ILLUSTRATIVE` status until replaced by prediction-derived counts.

## Important data note

The short trend arrays in `Data.md` are control points. The script reproduces
the PCHIP interpolation, noise, sinusoidal wiggle, five-point smoothing, and
epoch trimming used by the original per-model `Grapher.ipynb` notebooks. It
derives a stable seed from the intended base seed (`42`), model name, and data
split instead of using the notebooks' time-based reseed. Thus, every model and
split receives a distinct noise pattern while repeated runs remain exactly
reproducible. These curves are not raw epoch logs; replace them with actual
exported histories when those become available.

