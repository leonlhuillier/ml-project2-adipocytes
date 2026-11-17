# ML Project 2 – Segmentation des adipocytes de la moelle osseuse

Projet CS-433 (EPFL) en partenariat avec un laboratoire : segmentation d'instances des
adipocytes sur des crops H&E de biopsies de moelle osseuse, pour mesurer leur nombre,
leur surface et la distribution de leurs tailles.

Doc de cadrage du projet : https://claude.ai/artifact/R4Bi9uKyAouwUfYSzESBuU

## Structure

```
.
├── data/            # données du labo (NON versionnées, voir plus bas)
├── envs/            # environnements conda (StarDist / Cellpose 3)
├── notebooks/       # exploration et figures
├── scripts/         # scripts lançables (tests, entraînement, évaluation)
├── src/adipocytes/  # code partagé : chargement, évaluation, pavage
├── results/         # sorties générées (NON versionnées)
└── reports/         # rapport final et figures retenues
```

## Installation

Avec [Miniforge](https://github.com/conda-forge/miniforge), dans le Miniforge Prompt :

```bash
conda env create -f envs/environment-stardist.yml    # StarDist + TensorFlow
conda env create -f envs/environment-cellpose3.yml   # Cellpose 3 (cyto3) + PyTorch
```

Puis `conda activate stardist` ou `conda activate cellpose3` selon l'outil.

**Windows :** au premier `StarDist2D.from_pretrained(...)`, si l'erreur `WinError 1314`
apparaît, copier `C:\Users\<vous>\.keras\models\StarDist2D\2D_versatile_he\2D_versatile_he_extracted`
dans le même dossier sous le nom `2D_versatile_he`, puis relancer.

## Données

Les images ne sont **jamais** poussées sur GitHub (volumineuses, et propriété du labo).
Chaque membre place sa copie locale dans `data/`, par exemple :

```
data/ground_truth_round_2/
├── train/{images,masks}/        # 263 crops 512×512 RGB + masques d'instances (uint16)
└── test/{images,masks,labels,QC-Results}/
```

## Test rapide

```bash
conda activate stardist
python scripts/smoke_stardist.py chemin/vers/crop.tif results/sortie.png
```

Résultat attendu sur un crop d'exemple : `prob : (256, 256) | dist : (256, 256, 32)` puis
~232 objets détectés (des noyaux : le modèle H&E pré-entraîné ne voit pas les adipocytes).

## Règles d'équipe

- Une branche par tâche (`git switch -c baseline-cellpose`), puis pull request vers `main`.
- Pas de données, de modèles entraînés ni de gros fichiers dans le dépôt.
- Les notebooks : vider les sorties avant de committer si elles sont lourdes.
- Split train/val/test **par lame/patient**, jamais par crop.
