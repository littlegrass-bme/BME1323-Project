# Skin Type, Age, and Errors in Skin Lesion Classification

BME1323 · Medical Statistics and Data Analysis · ShanghaiTech University

[Read the report](paper/BME1323_Final_Report_EN.pdf) or inspect the [aggregate tables](results/tables/). Figure numbers in the paper follow citation order. The figure atlas source under `results/` numbers all 19 graphics in analysis order.

## 1. Inspect or redraw the results without patient records

Run the following commands from this extracted directory. They use relative paths. The checksum verifier and the table exporter need only the Python standard library. Python 3.9.25 was used for the reference run. The release includes a machine-readable list of file hashes in `checksums.json`.

```sh
python verify.py
python src/ieee/tables.py --results results/results.json --out rebuilt/tables
python -m pip install -r requirements-figures.txt
python src/ieee/figures.py --results results/results.json --out results/figures
```

The default face is Times New Roman, regular and bold. Supply `--font-dir` to point to licensed font files, or specify another installed face with `--font`. If a different font changes the line breaks, inspect the exported graphics at their intended width. Font files are external. Optionally add `--chinese-font "Microsoft YaHei"` to produce three Chinese diagrams alongside the English versions.

The figure command writes vector PDF and SVG, 720 dpi PNG, 300 dpi slide PNG, and an index of sizes and checksums. Use `--formats pdf` for PDF alone. To rebuild the report from the six supplied figure PDFs and to make the full atlas after drawing the figures, use a LaTeX installation with the packages named in the sources. Tectonic was used here.

```sh
tectonic --keep-logs paper/main.tex
tectonic --keep-logs results/figure_atlas.tex
```

The supplied report is named `BME1323_Final_Report_EN.pdf`. TeX writes `main.pdf` on a rebuild. The local `IEEEtran.cls` retains its original license header. Font packaging and PDF metadata can vary between installations.

## 2. Prepare a full offline replay

Use a separate Python 3.9 environment. The reference system used Windows, PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.8. For that combination, install the matching PyTorch wheels first. For a different platform, consult the [PyTorch wheel matrix](https://docs.pytorch.org/get-started/previous-versions/). CPU execution is supported by the feature extractor. Machine precision and training time depend on the device.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

For an exact record of the 35 installed package versions on the reference machine, see `requirements-windows-cu128.lock`. To recreate that environment using uv in an activated, empty Python 3.9.25 environment on Windows x86-64, use these commands instead of the installation commands above.

```sh
uv pip install --torch-backend cu128 --only-binary :all: --no-config -r requirements-windows-cu128.lock
uv pip check
```

The lock records package versions. It does not pin hardware, drivers, or font files. The environment must be installed before going offline.

### Data access and layout

Obtain authorized copies of [Diverse Dermatology Images from Stanford](https://ddi-dataset.github.io/) and [PAD-UFES-20, Mendeley Data version 1](https://data.mendeley.com/datasets/zr7vgbcyr2/1). Review the data terms before use. DDI is for noncommercial research and requires permission for redistribution. The code package contains aggregate estimates only. Keep the source files and private work directories outside the public repository.

The example uses a sibling folder called `inputs`. Keep PAD's three image archives intact. Use the original CSV bytes, image names, and zip contents. Exporting a CSV through spreadsheet software can change its hash.

```text
../inputs/
  ddi_data/
    ddi_metadata.csv
    Files_files/                   656 original images
  PAD-UFES-20/
    metadata.csv
    images/
      imgs_part_1.zip
      imgs_part_2.zip
      imgs_part_3.zip
```

Two pretrained weights must be present before verification. Use the normal Torch hub cache, or provide `--torch-home ../torch-cache` to both commands if your layout is as follows.

```text
../torch-cache/hub/checkpoints/
  resnet50-11ad3fa6.pth
  vit_b_16-c867db91.pth
```

The official weight files are [ResNet-50, ImageNet-1K V2](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) and [ViT-B/16, ImageNet-1K V1](https://download.pytorch.org/models/vit_b_16-c867db91.pth). The input checksums and the rule for hashing an image set are in [study.json](study.json). If a digest differs, check the data version and the unpacking layout. The replay will stop on a mismatch.

### Execute the analysis

```sh
python src/reproduce.py check --data-root ../inputs
python src/reproduce.py run --data-root ../inputs --run-dir ../runs/replay-01
python verify.py --run-dir ../runs/replay-01
```

The example assumes the default Torch cache. Choose a new, private run directory for each execution. The runner checks the inputs, copies the 33 required sources, and runs 20 stages from that new location. It reads PAD images directly from the archives. Every analysis stage has its own log. Run with Python assertions enabled. A failed stage stops the run and leaves its log and partial outputs available.

`run.json` records the software versions, device, source digests, cohort files, output hashes, and elapsed time. The verifier checks the release inventory against this manifest, verifies every recorded output, and compares `outputs/summary/results.json` with the released aggregate. If values differ, it prints the first differing fields and returns a nonzero status. A changed device or dependency can affect near ties, model selection, and thresholds. Inspect the corresponding fold records before using such a run as a replacement.

To redraw from the new run, pass `--results ../runs/replay-01/outputs/summary/results.json` to the two plotting and table commands in section 1. Keep the full run private. It contains per-image and per-lesion keys and predictions, even after the original data directory is detached.

## 3. What the code estimates

- **Cohorts.** DDI contributes 651 images after duplicate adjudication. Linkage to individual patients is unavailable. PAD contributes 1,546 photographs of 1,236 lesions from 966 patients. The age analysis uses 1,224 lesions from 961 patients. The primary specificity comparison covers 404 benign lesions from 349 patients. Five patients with discordant age bands contribute to overall evaluation.
- **Validation.** Both cohorts use five outer folds and four inner folds. PAD assigns patients to folds. Training uses individual images. The mean of image probabilities within a lesion enters threshold selection and scoring. DDI uses image folds. The main allocation seed is 42. The PAD inner assignments use 43 within each outer training set. Nine further allocations use child seeds from NumPy's `SeedSequence(42)`.
- **Decision rule.** Predict malignancy for scores at or above the cutoff. Select the primary cutoff on inner benign scores to attain at least 80% specificity. The run stops if no observed benign cutoff meets the target. A value above the target is valid when an exact match is impossible. The observed test specificity is allowed to differ. The remaining rules target sensitivity, accuracy, a fixed cutoff, maximum Youden index, or a common target index.
- **Direction.** The DDI gap is sensitivity for FST V–VI minus I–II. The PAD gap is specificity at age 65 or above minus below age 50. A signed change subtracts the reference gap from the candidate gap. An absolute reduction subtracts the candidate's absolute gap from the reference's absolute gap. A range reduction uses all three groups.
- **Inference.** The same 50,000 draws pair methods within each dataset. Resample images within FST and outcome strata in DDI. In PAD, resample patients within age band and benign/malignant composition strata. The intervals condition on the fitted out-of-fold predictions and thresholds. The independent preprocessing comparison uses 2,000 paired DDI draws. Refitting on ten allocations checks sensitivity to partition choice.
- **Multiplicity.** One family contains the six model gaps at one rule for one metric in one dataset. A second family contains five signed changes from M1. The paired table identifies each exploratory family and its size. Adjustments apply within families. Youden's index is a linear transformation of balanced accuracy. No extra hypothesis is counted for it.
- **Noninferiority.** The lower limit of each two-sided 95% paired AUC interval must exceed the negative margin. The reported margins are 0.01, 0.02, and 0.03 AUC units. These are exploratory decisions per contrast. The study does not establish a clinically acceptable margin.
- **Calibration.** The PAD M3b sensitivity analysis groups the sigmoid calibration folds by patient, also refitting the scaler and changing the calibration implementation. Temperature scaling and a proxy-group logit adjustment use training data. The internal `FairCal` suffix identifies the proxy adaptation described in the paper.

## 4. Find the evidence

| File under `results/tables/` | Rows | Reading guide |
|---|---:|---|
| `models.csv` | 55 | Baselines, additional heads, controls, and calibrations. Pooled and same-fold AUC have distinct pair sets. |
| `endpoint_counts.csv` | 165 | Three group denominators per model, errors, and the paired switches from M1 for the six baselines. |
| `thresholds.csv` | 72 | Two cohorts, six models, six rules. The primary endpoint is sensitivity in DDI and specificity in PAD. Columns 1–3 follow the displayed group order. |
| `threshold_secondary.csv` | 216 | The other three metrics for each row above. These two files contain 48 families of six tests. |
| `paired.csv` | 354 | Candidate minus reference for signed changes and AUC, reference minus candidate for reductions. The interval field identifies projected bounds. |
| `refits.csv` | 80 | Ten allocations for three DDI models and five PAD models. |
| `calibration.csv` | 10 | Brier score, signed mean prediction bias, and ECE at three bin counts for selected methods. |
| `group_calibration.csv` | 165 | Brier score, bias, and ten-bin ECE within each recorded group. |
| `empirical_check.csv` | 22 | Numerical convolution of stratified empirical count distributions for the primary six gaps and five changes in each cohort. |
| `preprocessing.csv` | 60 | Six paired comparisons among P0–P3 for each of two DDI models and five metrics, including the signed sensitivity gap. Each set of six forms a separate Holm family. |
| `planning.csv` | 8 | Detectable decreases and hypothetical within-patient correlations for sample-size planning. |

Rates and changes are fractions in the tables. Multiply rate differences by 100 for percentage points. AUC changes remain in AUC units. A blank inferential field denotes an inapplicable quantity, such as a tail test for a projected interval. The JSON includes diagnostic-mix checks, age coding, paired errors, and the arm-specific preprocessing results. Its `family` fields identify the sets of Monte Carlo tests. The unstratified PAD check uses a separate six-model family. Each of the two empirical-distribution checks (inclusive and strict tails) uses its own six gaps and five changes per cohort.

The source modules under `src/audit/` check cohort construction, reuse aligned out-of-fold scores for paired inference, and export the aggregate object. `src/reproduce.py` lists the executable stages. The remaining source files are imported by those stages or by the drawing commands. The full replay uses original data only. No table in the released results is a training input.
