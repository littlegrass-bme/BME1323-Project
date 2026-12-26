# Skin Type, Age, and Errors in Skin Lesion Classification

Mengyao Dai · BME1323 · ShanghaiTech University

The English conference paper is `BME1323_Final_Report_EN.pdf`. Its self-contained IEEEtran source is in `paper/`. The submission includes Python code, input fingerprints, aggregate results and a checksum manifest. No individual predictions, clinical photographs, identifiers from patient records or model checkpoints are distributed.

## Check the published comparisons

Extract the archive. From its root, run the following command with Python 3.9 or newer. The checker uses the standard library.

```text
python check_aggregates.py
```

This checks the archive files against `SHA256SUMS.txt`, recomputes the 72 model-by-operating-rule comparisons from aggregate rates, verifies 48 six-model Holm families, and checks the two PAD strategies in Table III. The point estimates for signed change, range reduction and minimum gain are +12.6, +10.0 and +6.8 percentage points for Group DRO, and +9.7, +8.7 and +5.9 for feature fusion. Re-estimating the bootstrap distributions requires the source data.

## Rebuild from licensed data

The study used Python 3.9.25, PyTorch 2.8.0 and torchvision 0.23.0. The tested CUDA build used CUDA 12.8. Use a compatible PyTorch build for the machine, then install `requirements.txt` in a dedicated environment. The reference computing environment and file digests are in `study.json`. Leave several GB of space for extracted images, predictions and temporary files. The code reads the two original data releases from a parent directory called DATA below.

- Obtain personal research access through the [DDI study website](https://ddi-dataset.github.io/). Respect the original research agreement. Use the 656-image release and its metadata. The benchmark rechecks the four duplicate candidates recorded in stage 12.
- Obtain [PAD-UFES-20 version 1](https://doi.org/10.17632/zr7vgbcyr2.1) from Pacheco et al. Keep the three original image archives intact.
- Pre-cache the torchvision DEFAULT weights for ResNet-50 and ViT-B/16 in the PyTorch Hub checkpoints directory. The exact filenames and SHA-256 digests appear in `study.json`. The preflight checks all source and weight SHA-256 digests against the study manifest before training. It also verifies that the PAD archives match their metadata.

```text
DATA/
  ddi_data/ddi_metadata.csv
  ddi_data/Files_files/            (656 images)
  PAD-UFES-20/metadata.csv
  PAD-UFES-20/images/imgs_part_1.zip
  PAD-UFES-20/images/imgs_part_2.zip
  PAD-UFES-20/images/imgs_part_3.zip
```

Replace DATA below with the path to that parent directory. Run one command at a time from the extracted archive root. Use normal Python execution with assertions enabled.

```text
python -X utf8 -B src/audit/primary_from_source.py --check --rebuild-only --data-root "DATA"
python -X utf8 -B src/audit/primary_from_source.py --run --rebuild-only --data-root "DATA"
python -X utf8 -B src/audit/extensions_from_source.py --data-root "DATA"
```

The first two commands check prerequisites and create a fresh private tree in `cache/source_trial/`. In this distribution, `--rebuild-only` skips comparison with the author's private case-level predictions. It still performs full training and evaluation. The completion record `cache/source_trial/primary_replay_summary.json` identifies the tree and logs. Keep the generated tree private. It contains source-derived images and case-level files.

The third command uses the latest completed primary tree. Before preprocessing, it compares the source and weight digests to the completed primary run. It fits DDI preprocessing arms, training and fusion strategies, reconstructs the extended tables, checks 15 displayed tables including Table 3b, recomputes the two five-comparison families against M1 and 32 preprocessing rows, and runs the grouped calibration and age-coding sensitivity analyses. The named stages are `preprocess`, `training`, `tables` and `sensitivity` in that order. Rerun a specific stage with `--stage` when its prerequisites exist. Use `--stage verify` for the aggregate table comparison alone. Timing varies by hardware. Differences across library versions or hardware should be traced to full-precision outputs before interpreting a change in a rounded table.

## Figures and paper

After the statistical stages finish, run the following command on a machine with Times New Roman and Microsoft YaHei installed. It builds the 18 English figures, three bilingual workflow pairs and three print assets in the private trial. The only photographs in the 18-figure set come from the PAD release and carry the original attribution and license.

```text
python -X utf8 -B src/audit/extensions_from_source.py --stage figures --data-root "DATA"
```

The paper can also be compiled independently with `tectonic paper/main.tex` from this directory. Its three vector figures are bundled. The class file retains its original distribution notices.

## Units, split rules and summaries

- DDI contains 651 retained images after duplicate review. FST and malignancy define image strata. Patient linkage is unavailable. The signed contrast is sensitivity in V–VI minus I–II.
- PAD uses a patient plus lesion key. After exclusions the overall set contains 1,546 images of 1,236 lesions in 966 patients. The age analysis includes 1,224 lesions in 961 patients. The specificity denominator is 404 benign lesions. The contrast is age 65 or older minus under 50. Lesions from the same patient remain together in the outer and inner splits and in resampling. The support vector classifier's internal probability calibration was tested separately.
- Both cohorts use five outer and four inner folds. The global seed is 42. Inner predictions determine hyperparameters and the operating threshold. PAD image probabilities are averaged within lesion. Bootstrap samples reuse the same images or patients across paired models.
- `outputs/reviewed/fairness` contains Tables 1, 2, 5, 8 and 9. `outputs/fairness/tables` contains Tables 3, 3b, 4, 6, 7 and 10–14. The two JSON files for fusion and disease mix in that folder contain only the sections used here. The current demographic results live in `outputs/reviewed/fairness/demographic_results.json`.
- The per-cohort JSON files document primary estimates. The DDI threshold source points to the current per-cohort path inside the rebuilt trial. We omitted an obsolete set of secondary operating points from the PAD summary. The current rules and full-precision results are in `outputs/reviewed/fairness/ext_multithreshold_results.json`. Use clustered bootstrap comparisons for PAD. Ordinary lesion-level tests and case-level feature screens are descriptive.

The trial audit reproduces the paired comparisons and subgroup counts. Only the author’s archived release can support a count of decisions changed since that release. The component scripts under `src/` use project-relative paths. Run the two entry points above to keep the bundled reference summaries and new estimates separate.
