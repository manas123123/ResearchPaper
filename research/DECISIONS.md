# Decision record

Updated 2026-12-12. Entries below record explicit direction in the user's project brief. They do not certify that the described implementation or measurements have been independently verified. Add subsequent approvals with date, scope, and rationale.

| Date | Decision and rationale | Status |
|---|---|---|
| 2026-12-12 | Use the six-model comparison with CGV as the **reproduced** baseline and LGS as the proposed framework. LGV has the highest supplied validation accuracy; LGS is selected for the reported accuracy/computation trade-off. | User-provided direction |
| 2026-12-12 | Use the six-model values in `PROJECT_CONTEXT.md` as the current reported results. Older manuscript and archive tables are superseded; do not silently update experimental values. | User-provided direction |
| 2026-12-12 | Formulate prediction as one binary event over the next three timesteps from eight historical observations; `0` = LoS and `1` = NLoS. Balance training data only. | User-provided direction; dataset construction still to verify |
| 2026-12-12 | Keep the proposed documented branches and GRU dimensions in `PROJECT_CONTEXT.md` as the working architecture. Flag conflicting files rather than choosing unsupported implementation settings. | User-provided direction; implementation still to verify |
| 2026-12-12 | Preserve the existing Abstract and Introduction pending individual review. Treat current Sections II, V, VI, and VII as stale; do not rewrite manuscript during initialization. | User-provided workflow |
| 2026-12-12 | Preserve `archives/Graphs.zip` as the original reference and work from `assets/Graphs/`. Keep generated curves and illustrative confusion matrices distinct from measurements. | User-provided workflow |

No later section-level manuscript approval has been recorded in this repository yet.
