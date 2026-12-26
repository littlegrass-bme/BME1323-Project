# BME1323 output map

Start with the [result selection guide](reviewed/README.md). The DDI, PAD and fairness archives are retained exactly as captured at the start of the audit. Updated files live under `reviewed/`.

| Folder | Purpose |
|---|---|
| [reviewed](reviewed/README.md) | Current secondary thresholds, demographic models, missing-value corrections and checks. |
| [report_figures](report_figures/README.md) | Eighteen English conference figures, 300 DPI PNGs and vector PDFs. |
| [workflows](workflows/README.md) | Three separate English and Chinese workflow pairs in PDF, SVG and PNG. |
| [audit](audit/repository_inventory.json) | Reproduction evidence, source inventory and release checks. |
| `ddi/` and `pad/` | Original tables, prediction files and supporting analyses. Keep the record-level data and source photographs local. |
| `fairness/` | Historical training and extension results. Use the selection guide to choose current tables. |
| `archive/dermacon/` | Discontinued analysis. Excluded from the study and submission. |

`output_layout.json` describes the earlier flat-directory migration. Its paths are historical. The current inventory comes from `src/45_settle_output_layout.py`. The inventory excludes its own audit directory and moves no files.
