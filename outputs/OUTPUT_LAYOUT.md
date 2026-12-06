# Output layout: DDI and supplementary datasets

Two workstreams write into `outputs/`. To stop them overwriting each
other, ownership is recorded here and each stream is assigned its own
subtree. Nothing has been moved yet: existing paths stay valid so that
reports and in-flight work are not broken.

| stream | target subtree | files now |
|---|---|---|
| DDI main pilot | `outputs/ddi/` | 68 |
| supplementary datasets | `outputs/pad/` | 60 |
| unclassified | `outputs/unclassified/` | 0 |

## Rule going forward

- DDI scripts (`01`-`19`, `40`-`49`) write only under `outputs/ddi/`.
- Supplementary-dataset scripts (`20`-`39`) write only under `outputs/pad/`.
- Script number ranges are disjoint, so a new file cannot silently
  collide the way `34_preprocess_profile.py` collided with
  `34_padufes_nested_cv.py`.

## Migration

See `outputs/output_layout.json` for the exact current-to-target path of
every file. The move should be done when neither workstream is mid-run,
followed by updating the output path constants in the writing scripts.
