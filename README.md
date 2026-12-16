# Bone marrow adipocyte segmentation

This CS-433 project segments individual adipocytes (fat cells) in H&E-stained bone marrow biopsy images. We use the resulting masks to study cell counts, sizes and fat fraction, which correspond to the proportion of the image occupied by adipocyte. We compare StarDist and Cellpose 2, including models fine-tuned with and without augmentation, with a threshold-and-watershed baseline and the laboratory model predictions provided with the data as a reference. We also evaluate robustness to image perturbations.

Run the commands below from the main project folder, `ml-project2-adipocytes`, which contains folders such as `scripts/`, `data/` and `notebooks/`. 

## Repository structure

```text

├── data/                          # Local laboratory data and generated images
├── envs/
│   ├── environment-stardist.yml   # StarDist / TensorFlow environment
│   └── environment-cellpose2.yml  # Cellpose 2 / PyTorch environment
├── notebooks/
│   ├── 01_exploration_donnees.ipynb  # Initial data exploration
│   ├── 02_baselines.ipynb           # Initial baseline experiments
│   ├── 03_finetuning_stardist.ipynb # Initial StarDist fine-tuning
│   ├── 06_visualization.ipynb       # Visualization of augmented images
├── scripts/
│   ├── augment.py                 # Generate training and robustness images
│   ├── train_stardist.py          # Fine-tune StarDist
│   ├── train_cellpose.py          # Fine-tune Cellpose 2
│   ├── predict.py                 # Save predicted masks
│   ├── evaluate.py                # Score predictions against ground truth
│   ├── figures.py                 # Generate report figures and numbers
│   └── show_predictions.py        # Visualize predictions for each test crop
├── src/adipocytes/
│   ├── __init__.py                # Python package marker
│   ├── data.py                    # Load, deduplicate, split and rescale crops
│   ├── augmentation.py            # Image and mask transformations
│   ├── baselines.py               # Threshold and watershed baseline
│   ├── models.py                  # Model loading and segmentation
│   ├── evaluate.py                # Matching, metrics and confidence intervals
│   └── viz.py                     # Visualization helpers
├── models/                        # Generated trained models (not versioned)
├── results/                       # Generated predictions and scores
├── reports/
│   ├── report.tex                 # Report source
│   ├── report_numbers.tex         # Numbers generated for the report
│   ├── IEEEtran.cls               # LaTeX document class
│   ├── notes_2026-11-11.md        # Earlier experimental notes
│   └── figures/                   # Report figures
└── README.md                      # Root project guide
```


## Dataset

The dataset was povided by our professor and belongs to the partner laboratory and is not included in the repository. Place a local copy in `data/ground_truth_round_2/` (the code also accepts `data 2/ground_truth_round_2/`):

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

Images and masks are paired by filename. Each mask is a 16-bit label image: `0` is background and each positive integer identifies an individual adipocyte. Masks may therefore look black in a regular image viewer. Many crops appear twice under different names. Duplicate images are identified and removed based on theur pixel values. The given train and test folders contain 263 and 29 image files respectively, corresponding to 130 and 15 unique crops before excluding missing annotations.

The pipeline keeps the laboratory test folder for testing and splits its train folder randomly by crop into training and validation sets with seed 42. After excluding two crops with missing annotations, this gives 98 training, 31 validation and 14 test crops. Because the split is by crop, crops from the same slide can appear in different sets. The data include numbered slides and `.ndpi` images have different scales, so larger images are resized by a factor 
0,25 to make cell sizes more consistent. 

## Environments and installation
To create the required Conda environments, run the following commands in your terminal : 

```bash
conda env create -f envs/environment-stardist.yml
conda env create -f envs/environment-cellpose2.yml
```

Each YAML file specifies the environment name, Python version and packages that Conda and pip install. `stardist` uses Python 3.11, TensorFlow, StarDist and CSBDeep; `cellpose2` uses Python 3.10 and Cellpose 2.3.2 with PyTorch. Both include common image-processing and plotting packages. They are separate because the model libraries and their dependency versions can conflict; activate the environment corresponding to the model or script you are running.

## How to run the project 

Open a terminal in the repository root. All commands below should be run from this location.

### Running the basline method

This runs the threshold-and-watershed method on the original test images without training a model:

```bash
conda activate stardist
python scripts/predict.py threshold
python scripts/evaluate.py
```

The predicted instance masks are saved in `results/predictions/threshold/test/`, with one TIFF per test crop. The evaluation prints the test F1 score and writes per-image results to `results/scores.json`. If robustness images already exist, prediction and evaluation include those as well. 

### Full experiment

Run the following steps in order to reproduce the complete comparison. 

1. **Generate augmented images.** Activate the StarDist environment and run:

   ```bash
   conda activate stardist
   python scripts/augment.py
   python scripts/augment.py --robustness
   ```

   The first command creates five augmented copies of each training and validation crop under `data/ground_truth_round_2/augmented/train/` and `val/`. The second creates perturbed test copies under `augmented/robustness/` for robustness evaluation. Each generated set contains images, masks and a manifest. These files are needed for the augmented training runs and full robustness comparison.

2. **Train and run StarDist.** In the same environment:

   ```bash
   python scripts/train_stardist.py --name sd_he_noaug
   python scripts/train_stardist.py --name sd_he_aug --augmented
   python scripts/train_stardist.py --name sd_he_aug_last --last-epoch-of sd_he_aug
   python scripts/predict.py threshold sd_he_noaug sd_he_aug sd_he_aug_last
   ```

   The first two commands fine-tune the pretrained H&E model without and with generated images. The third uses the last-epoch weights from `sd_he_aug` and selects its thresholds; it does not retrain. Training outputs, including weights and training histories, go into `models/<name>/`. The prediction command saves masks for the baseline and each StarDist run under `results/predictions/<method>/`.

3. **Train and run Cellpose 2.** Switch environments in the same terminal:

   ```bash
   conda activate cellpose2
   python scripts/train_cellpose.py --name cp2_noaug
   python scripts/train_cellpose.py --name cp2_aug --augmented --lowmem
   python scripts/predict.py cyto2 cp2_noaug cp2_aug
   ```

   These commands train models without and with augmentation, then predict with both trained models and the pretrained `cyto2` model. `--lowmem` reduces memory use for the augmented run. Checkpoints and training information are written under `models/<name>/`, predicted masks go under `results/predictions/<method>/`.

4. **Evaluate and visualize.** Once predictions for all methods have been generated, run the following in either environment:

   ```bash
   python scripts/evaluate.py
   python scripts/figures.py
   python scripts/show_predictions.py

   ```

The evaluation script compares the predicted masks with the ground-truth masks and saves the performance metrics in `results/scores.json`. The figures script generates the figures and numerical results used in the report. The visualization script allows to visually compare the prediction of the different methods. Comparison images are saved in `reports/figures/predictions/`. 
It is important that the predictions have been generated fro all methods before running the figure and visualization scripts.

   

