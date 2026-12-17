# Bone marrow adipocyte segmentation

This CS-433 project segments individual adipocytes (fat cells) in H&E-stained bone marrow biopsy images. We use the resulting masks to study cell counts, sizes and fat fraction, the proportion of image area occupied by adipocytes. We compare StarDist, Cellpose 2 and Cellpose-SAM, including models fine-tuned with and without augmentation, with a threshold-and-watershed baseline and the laboratory model predictions provided with the data as a reference. We also evaluate robustness to image perturbations.

Run the commands below from the main project folder, `ml-project2-adipocytes`, which contains folders such as `scripts/`, `data/` and `notebooks/`.

## Repository structure

```text
.
├── data/                            # Local laboratory data and generated images
├── envs/
│   ├── environment-stardist.yml     # StarDist / TensorFlow dependencies
│   ├── environment-cellpose2.yml    # Cellpose 2 / PyTorch dependencies
│   └── environment-cellpose-sam.yml # Cellpose 4 / Cellpose-SAM dependencies
├── notebooks/
│   ├── 01_exploration_donnees.ipynb # Dataset exploration
│   ├── 02_baselines.ipynb           # Initial segmentation baselines
│   ├── 03_finetuning_stardist.ipynb # StarDist training, evaluation and learning curves
│   ├── 04_visualization.ipynb       # Original and augmented image comparisons
│   ├── 05_cellpose_sam.ipynb        # SAM inference, scoring and prediction overlays
│   └── 06_models_comparison.ipynb   # Model comparison, counts, sizes and fat fraction
├── scripts/
│   ├── augment.py                  # Generate augmented train/validation or perturbed test copies
│   ├── train_stardist.py           # Fine-tune pretrained StarDist H&E weights
│   ├── train_cellpose.py           # Fine-tune Cellpose 2 cyto2 weights
│   ├── train_cellpose_sam.py       # Fine-tune pretrained Cellpose-SAM
│   ├── predict.py                  # Shared prediction entry point, including SAM
│   ├── evaluate.py                 # Score predictions and export adipocyte measurements
│   ├── training_effects.py         # Compare individual training augmentations on original test images
│   ├── adipocyte_measurements.py   # Export counts, cell sizes and fat-fraction tables/figures
│   ├── figures.py                  # Generate figures and numbers for the original report
│   └── show_predictions.py         # Visual comparison of the original baseline/StarDist/Cellpose 2 runs
├── src/adipocytes/
│   ├── __init__.py                 # Python package marker
│   ├── data.py                     # Load, deduplicate, split and rescale crops
│   ├── augmentation.py             # Image and mask transformations
│   ├── baselines.py                # Threshold and watershed baseline
│   ├── models.py                   # Shared adapters for StarDist, Cellpose 2 and Cellpose-SAM
│   ├── cellpose_sam.py             # Cellpose-SAM loading and segmentation helpers for training
│   ├── evaluate.py                 # Matching, metrics and bootstrap confidence intervals
│   └── viz.py                      # Visualization helpers
├── models/                         # Local trained weights and histories (not versioned)
├── results/                        # Local predictions, scores, training effects and measurements
├── reports/
│   ├── report_numbers.tex          # Generated numbers for the report
│   ├── IEEEtran.cls                # LaTeX document class
│   ├── notes_2026-11-11.md         # Earlier experimental notes
│   └── figures/                    # Saved report figures
└── README.md                       # Project setup and execution guide
```


## Dataset

The dataset was provided by our professor, belongs to the partner laboratory and is not included in the repository. Place a local copy in `data/ground_truth_round_2/` (the code also accepts `data 2/ground_truth_round_2/`):

```text
data/ground_truth_round_2/
├── train/
│   ├── images/     # Training image crops, in TIFF format
│   └── masks/      # Corresponding annotated instance masks
└── test/
    ├── images/     # Held-out image crops
    ├── masks/      # Corresponding annotated instance masks
    ├── labels/     # Laboratory model predictions, not ground truth
    └── QC-Results/ # Laboratory quality-control outputs, if provided
```

Images and masks are paired by filename. Each mask is a 16-bit label image: `0` is background and each positive integer identifies an individual adipocyte. Masks may therefore look black in a regular image viewer. Many crops appear twice under different names. Duplicate images are identified and removed based on their pixel values. The given train and test folders contain 263 and 29 image files respectively, corresponding to 130 and 15 unique crops before excluding missing annotations.

The pipeline keeps the laboratory test folder for testing and splits its train folder randomly by crop into training and validation sets with seed 42. After excluding two crops with missing annotations, this gives 98 training, 31 validation and 14 test crops. Because the split is by crop, crops from the same slide can appear in different sets. The data include numbered slides and `.ndpi` slides at different scales. Crops from `.ndpi` slides are resized by a factor of 0.25 to make cell sizes more consistent; predicted masks are restored to the original resolution before scoring.

The dataset used in this project is publicly available on

[Hugging Face](https://huggingface.co/datasets/Annabignens/bone-marrow-adipocyte-segmentation).
Go to Files and Versions and download ⁠ data.zip ⁠ and extract it into the root directory of the project.

## Environments and installation

Install Conda, then create the environments you need from the main project folder:

```bash
conda env create -f envs/environment-stardist.yml
conda env create -f envs/environment-cellpose2.yml
conda env create -f envs/environment-cellpose-sam.yml
```

Each YAML file declares the environment name, Python version and packages installed by Conda and pip.

| Environment | Python | Main dependencies | Used for |
| --- | --- | --- | --- |
| `stardist` | 3.11 | TensorFlow, StarDist, CSBDeep, JupyterLab | StarDist training/prediction, augmentation and the first four notebooks |
| `cellpose2` | 3.10 | Cellpose 2.3.2, with PyTorch installed as a dependency | Pretrained cyto2 and fine-tuned Cellpose 2 |
| `cellpose-sam` | 3.11 | Cellpose 4.2.1.1, PyTorch, imagecodecs, ipykernel | Cellpose-SAM training and inference, and the SAM/comparison notebooks |

Separate environments keep the model dependencies isolated. In particular, Cellpose 2 and Cellpose-SAM require different versions of the same `cellpose` package and cannot share one installation. Activate the matching environment before running a model. Evaluation of saved masks does not require loading model weights.

Cellpose-SAM is integrated in `src/adipocytes/models.py`: it loads the pretrained `cpsam_v2` checkpoint or a compatible fine-tuned checkpoint. As for Cellpose 2, images are converted to grayscale and the median cell diameter is estimated from training annotations only. Shared prediction code harmonizes image scale and restores masks to their original dimensions. The SAM adapter uses CUDA when available and otherwise runs on CPU; CPU execution can be slow. Pretrained weights may be downloaded on first use.

## How to run the project

Open a terminal in the main `ml-project2-adipocytes` folder, containing `scripts/`, `data/` and `notebooks/`. Run all commands below there. Copy the dataset into the expected location first. Commands generate local outputs; `models/` and `results/` are excluded from Git. A name such as `sd_he_noaug` identifies a model folder, not a source file.

### Run the threshold baseline

```bash
conda activate stardist
python scripts/predict.py threshold
python scripts/evaluate.py
```

Prediction creates one TIFF mask per test crop in `results/predictions/threshold/test/` and a `seconds_per_crop.txt` file in the method folder. Evaluation creates `results/scores.json` with per-image records and exports available cell measurements to `results/measurements/`. These files are created by the scripts, rather than supplied with the repository.

### Generate augmented training and validation data

```bash
conda activate stardist
python scripts/augment.py
```

This generates five additional images per training and validation crop, with corresponding masks and manifests in `data/ground_truth_round_2/augmented/train/` and `augmented/val/`. Run it before training with `--augmented`.

Robustness evaluation is a separate experiment. To create modified copies of the test images, run:

```bash
python scripts/augment.py --robustness
```

These copies go into `augmented/robustness/` and are used only for evaluation. When that folder exists, prediction and evaluation automatically include it and keep its scores separate from the original test scores. Skip this command to evaluate only the original test images when no robustness copies are present. The original report figure script expects robustness results.

### Train and predict with StarDist

```bash
conda activate stardist
python scripts/train_stardist.py --name sd_he_noaug
python scripts/train_stardist.py --name sd_he_aug --augmented
python scripts/train_stardist.py --name sd_he_aug_last --last-epoch-of sd_he_aug
python scripts/predict.py threshold 2D_versatile_he sd_he_noaug sd_he_aug sd_he_aug_last
```

The first two training commands fine-tune pretrained H&E weights without and with augmentation. The third reuses the last-epoch weights of `sd_he_aug` and chooses thresholds on the original validation crops. `2D_versatile_he` evaluates the pretrained model without fine-tuning. Outputs are stored in `models/<name>/` and `results/predictions/<method>/`. Use a new run name to preserve existing training outputs.

### Train and predict with Cellpose 2

```bash
conda activate cellpose2
python scripts/train_cellpose.py --name cp2_noaug
python scripts/train_cellpose.py --name cp2_aug --augmented --lowmem
python scripts/predict.py cyto2 cp2_noaug cp2_aug
```

`cyto2` is the pretrained reference. The default training budget is approximately 5,880 image presentations: 60 epochs without augmentation and 10 with augmentation for the supplied dataset. `--lowmem` reduces memory use.

The model-comparison notebook also uses separate 60-epoch runs to inspect learning curves under the same epoch count:

```bash
python scripts/train_cellpose.py --name cp2_noaug60 --epochs 60
python scripts/train_cellpose.py --name cp2_aug60 --augmented --lowmem --epochs 60
python scripts/predict.py cp2_noaug60 cp2_aug60
```

These are additional experiments, not aliases for `cp2_noaug` and `cp2_aug`. With an explicit epoch count, the script uses original validation crops and records loss histories.

### Train and predict with Cellpose-SAM

```bash
conda activate cellpose-sam
python scripts/predict.py cpsam_v2
```

This runs the pretrained model without fine-tuning and saves masks in `results/predictions/cpsam_v2/test/`. The pretrained weights may be downloaded on first use. The same inference experiment can also be run in `notebooks/05_cellpose_sam.ipynb`.

To train Cellpose-SAM on the adipocyte images, first generate the augmented data as described above, then run:

```bash
conda activate cellpose-sam
python scripts/train_cellpose_sam.py --name cpsam_noaug
python scripts/train_cellpose_sam.py --name cpsam_aug --augmented
```

The first run uses the original training images; the second also uses the generated training copies. By default, each run uses an approximately 5,880-image training budget: 60 epochs without augmentation and 10 with augmentation for the supplied dataset. The script also evaluates checkpoints on the original validation crops. Use a new `cpsam_` name if a run directory already exists; training does not overwrite it. You can check the data split and settings without training using `python scripts/train_cellpose_sam.py --dry-run` or `python scripts/train_cellpose_sam.py --augmented --dry-run`.

To generate predictions from the two trained models:

```bash
python scripts/predict.py cpsam_noaug cpsam_aug
python scripts/evaluate.py
```

The prediction command also works with existing trained models, without retraining. Each run must contain `models/<run>/run.json` and `models/<run>/models/<run>` (the final weights). Predictions are written to `results/predictions/<run>/test/` and can overwrite existing predictions for the same run. `evaluate.py` scores the saved masks; it does not retrain the model.

### Evaluate and inspect the results

After generating the predictions you want to compare, run:

```bash
python scripts/evaluate.py
python scripts/evaluate.py --csv
```

Run these in any of the project environments. The first command scores saved predictions, updates `results/scores.json` and exports measurements. The second prints a comparison table, including F1 confidence intervals, precision, recall, pixel IoU, count error and fat-fraction error, without rewriting the score file. It skips incomplete prediction sets. Keep complete masks and timing files for each method when running the normal evaluation command.

To refresh cell-count, area, diameter and fat-fraction exports separately:

```bash
python scripts/adipocyte_measurements.py
```

CSV tables and measurement figures are saved in `results/measurements/`. The three-model figures expect `sd_he_aug_last`, `cp2_aug60` and `cpsam_aug` predictions. Physical diameter calculations require TIFF metadata with micrometre calibration.

For the individual training-augmentation study, activate `stardist` and run:

```bash
conda activate stardist
python scripts/training_effects.py
#for generating the figure from saved results without retraining
python scripts/training_effects.py --plot
```

The first command runs multiple training experiments and can take substantial time. It compares individual transformations and a random mixture on unchanged test images, storing outputs in `results/training_effects/`.

The original report utilities remain available:

```bash
python scripts/figures.py
python scripts/show_predictions.py
```

They use the original threshold, StarDist and Cellpose 2 method list, they do not automatically add SAM panels. `figures.py` also needs the original experiment histories, augmented examples and robustness results. Use notebook 06 for the expanded model comparison. Prediction overlays from `show_predictions.py` are written to `reports/figures/predictions/`.

## Guide for pathologists

The saved segmentation masks can be used to measure adipocyte counts, cell sizes and the fraction of image area occupied by adipocytes. No retraining is needed to extract these measurements from existing predictions.

### Generate the measurements

From the project root, activate the environment and run:

```bash
conda activate cellpose-sam
python scripts/adipocyte_measurements.py
```

This command uses the annotated test dataset, existing prediction masks and evaluation results in `results/scores.json`. If predictions have been generated but not evaluated yet, run `python scripts/evaluate.py` first. The comparison figures require predictions and scores for all three runs: `sd_he_aug_last` (StarDist), `cp2_aug60` (Cellpose 2) and `cpsam_aug` (Cellpose-SAM). CSV tables are exported for the available evaluated runs.

### Find and read the results

Open the figures directly, or open the CSV tables in a spreadsheet application. All files are saved in `results/measurements/`.

| File | Information available |
| --- | --- |
| `counts.png` | Number of adipocytes per test image, compared with the manual annotations. |
| `area_distribution.png` | Distribution of individual adipocyte areas, in pixels², grouped by image source and compared with the annotations. |
| `coverage.png` | Percentage of each image occupied by segmented adipocytes, compared with the annotations. |
| `mean_areas.csv` | Mean adipocyte area in pixels² for each model and image source, with the relative error against the annotations. |
| `mean_diameters.csv` | Mean equivalent circular diameter in pixels and micrometres, with calibration information and relative errors. |
| `by_image.csv` | Per-image counts, matched, missed and extra detections, and annotated and predicted area percentages. |
| `summary.csv` | Results for each model: total counts, detection errors, mean absolute count error, mean area percentage, coverage error and median cell areas by image source. |

For figures together with their interpretation, open `notebooks/06_models_comparison.ipynb` and find the adipocyte count and size analysis section.

### Interpret the measurements and their limits

Counts include every segmented cell, including cells touching an image boundary. Areas describe the segmented regions in the image. The equivalent circular diameter is the diameter of a circle with the same area as a segmented cell; it does not measure the cell's longest axis. Area percentages describe image coverage, rather than a three-dimensional tissue volume fraction. Coverage errors in `summary.csv` are expressed in percentage points.

Pixel areas depend on image resolution, so compare them within the same image source. Conversion of diameters to micrometres requires valid ImageJ TIFF calibration, including the micrometre unit and X/Y resolution; the script stops if this calibration is missing. Compare the predicted segmentation masks with the ground truth to understand how detection and segmentation errors affect the adipocyte count and area measurements.

### Analysing new images outside the test dataset

The prediction and measurement commands described above currently operate on the project's test dataset. The measurement command requires reference annotation masks; it cannot directly analyse new, unannotated images.

Supporting new images would require an additional command that:

1. Loads the new images and the selected trained model.
2. Generates and saves the segmentation masks.
3. Exports adipocyte counts, individual cell areas and the percentage of image area occupied by adipocytes.
4. Saves cell outlines overlaid on the original images so the pathologist can review the segmentations.

**Manual annotations are not needed to obtain these measurements from predicted masks.** Without reference annotations, however, detection and segmentation errors cannot be calculated. Measurements in micrometres also require image calibration; uncalibrated images can only provide sizes in pixels.

This workflow for new images remains to be implemented. The commands above describe the analysis of the annotated test dataset.



## Running the notebooks

Open the notebook in VS Code and select the corresponding environment as its kernel, then run cells in order. Alternatively, launch `jupyter lab` from the `stardist` environment. To expose the SAM kernel to Jupyter, register it once:

```bash
conda activate cellpose-sam
python -m ipykernel install --user --name cellpose-sam --display-name "Cellpose SAM"
```

| Notebook | Environment | Purpose and required local inputs |
| --- | --- | --- |
| `01_exploration_donnees.ipynb` | `stardist` | Explore the laboratory images and masks. |
| `02_baselines.ipynb` | `stardist` | Inspect initial baseline experiments. |
| `03_finetuning_stardist.ipynb` | `stardist` | Preview transformations, optionally train, then inspect available models and their test predictions. The short `demo` model is excluded from comparisons. |
| `04_visualization.ipynb` | `stardist` | Inspect the earlier `augmented_train/` dataset. Requires its manifest with `generated_image`, `augmentation` and `host_image` columns; this is a different layout from the current `augment.py` output. |
| `05_cellpose_sam.ipynb` | `cellpose-sam` | Run SAM inference, save masks and local scores, compare available Cellpose 2 predictions and display overlays. |
| `06_models_comparison.ipynb` | `cellpose-sam` | Read saved results and training histories to compare StarDist, Cellpose 2 and SAM, including cell counts, sizes, fat fraction and per-image errors. |

Notebook 06 needs `results/scores.json`; its later sections also require the `cp2_noaug60`/`cp2_aug60` and SAM results, training-effect scores and exported measurements described above. Some StarDist values are explicitly taken from the earlier report when local runs are missing. The Kirsten comparison additionally needs the separately supplied `data/kirsten_data/` dataset (alongside `ground_truth_round_2/`) and `results/kirsten/scores.json`. Those external results are not generated by the main commands above. Run only the sections for which the required local files are available.
