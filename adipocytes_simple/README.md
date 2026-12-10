# Adipocyte segmentation – simple version

CS-433 project 2: instance segmentation of bone-marrow adipocytes on H&E crops, to measure their
number, area and size distribution. Same pipeline as the original repository, in 6 files.

## Files

| File | What it does | Replaces (original repo) |
| --- | --- | --- |
| `data.py` | list crops, remove duplicates, split, shrink ndpi slides ×0.25 | `src/adipocytes/data.py` |
| `metrics.py` | pixel IoU, F1 (Hungarian matching), count & fat-fraction errors, pavage | `evaluate.py`, `pavage.py` |
| `baseline.py` | threshold + watershed, and logistic regression + watershed | `baselines.py` |
| `augment.py` | flips/rotations, colour, add adipocyte, erase membrane, max filter | `augmentation.py`, `generate_augmentations.py`, `train_stardist.py` (augmenter) |
| `train.py` | train StarDist, choose thresholds on val, score test (`--evaluate` re-scores) | `train_stardist.py`, `evaluate_stardist.py` |
| `results.py` | one table with every model and baseline | – (new) |
| `cellpose_sam.py` | Cellpose-SAM zero-shot, same split and metrics | `scripts/cellpose_cyto3.py` |
| `notebooks/1_data.ipynb` | what is in the data | `01_exploration_donnees.ipynb` |
| `notebooks/2_results.ipynb` | augmentations, results, curves, per-source scores, sizes, pavage | `02`, `03`, `04`, `06` |

Removed: Cellpose 3 (script + environment, never ran; replaced by Cellpose-SAM), the duplicated `smoke_stardist.py`,
the Colab notebook (see below), `viz.py` (3 lines in the notebooks now).

## Setup

```bash
conda env create -f environment.yml     # or, in the existing env:  conda activate stardist
conda activate adipo                    #                           pip install scikit-learn
```
The lab data stays where it is: `data.py` looks for `data/` or `data 2/` in this folder and
the folders above it.

## Run (from this folder)

```bash
python baseline.py                              # 1 min  -> results/baselines.json
python train.py --init he --epochs 150          # ~1 h on CPU -> models/stardist_he_full_e150/
python train.py --init scratch --epochs 150
python train.py --init he --aug basic           # without copy-paste / membrane augmentations
python train.py --evaluate stardist_he_e150     # re-score a model already in models/
python results.py                               # the table for the report
```
On Google Colab (GPU, 10–30× faster): upload this folder and the data, `pip install stardist`,
then run the same `train.py` command and download `models/<name>/`.

## Cellpose-SAM (foundation model)

Cellpose 4 replaces the Cellpose 3 U-Net with the encoder of Segment Anything (ViT-L, ~300M
parameters), re-trained on many cell types. It needs its own environment (PyTorch):

```bash
conda env create -f environment-cellposesam.yml
conda activate cellposesam
python -c "import cellpose, torch; print(cellpose.version, torch.cuda.is_available())"
python cellpose_sam.py --max-crops 3      # quick test (first run downloads ~1 GB of weights)
python cellpose_sam.py                    # full zero-shot run -> results/cellpose_sam.json
python results.py                         # Cellpose-SAM now appears in the table
```
On CPU expect ~20 s per crop (~25 min for the full run); with a GPU, seconds.
Weights are cached in `C:\Users\<you>\.cellpose\models`. Model and data licence: CC-BY-NC.


## Method (all from the course)

- **CNN**: StarDist is a U-Net (convolutions, pooling, skip connections) trained with Adam;
  `--init he` = transfer learning from the pre-trained H&E nuclei model.
- **Data augmentation**: label-preserving transformations, applied on the fly (`augment.py`).
- **Model selection on validation only**: early stopping (best validation epoch), StarDist
  thresholds, logistic-regression threshold, pavage parameters. The test set is used once.
- **Logistic regression** baseline: per-pixel fat / not-fat classifier on colour features.

## Results (test = lab test folder, without the unannotated crop: 14 crops, 592 adipocytes)

Models retrained on 18 Nov 2026 with the current split (2 CPU cores). Full details: `report/report.pdf`.

| method | val F1 | test F1@0.5 | pixel IoU | count error / crop |
| --- | --- | --- | --- | --- |
| StarDist from scratch, basic aug., 100 ep (`scratch_basic_e100`) | 0.916 | 0.928 | 0.842 | 2.1 |
| StarDist fine-tuned, full aug., 60 ep (`he_full_e60`, selected on val) | **0.922** | 0.927 | 0.721 | 2.8 |
| StarDist fine-tuned, basic aug., 60 ep (`he_basic_e60`) | 0.918 | 0.924 | 0.773 | 3.4 |
| threshold + watershed | 0.713 | 0.662 | 0.386 | 28.6 |
| logistic regression + watershed | 0.670 | 0.621 | 0.381 | 31.1 |

Differences between the StarDist variants are not significant (paired bootstrap intervals
contain 0). The split is by crop (27 of 36 slides appear in several parts), so scores are
somewhat optimistic. `models_old_slide_split/` holds the 3 models from 11 Nov, trained on the
old slide split: do not score them on this test set, some test crops were in their training data.

## Checked against the original code (18 Nov 2026)

Same 145 crops, slides, families and split; identical baseline predictions; identical metrics,
pavage and simulated membranes; identical StarDist predictions; fine-tuned model on all 15 lab
test crops: F1 0.874 / pixel IoU 0.772, as in the original notes. One-epoch training with all
augmentations runs end to end.
