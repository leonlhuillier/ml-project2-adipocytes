# ML Project 2 – Segmentation des adipocytes de la moelle osseuse

Projet CS-433 (EPFL) en partenariat avec un laboratoire : segmentation d'instances des
adipocytes sur des crops H&E de biopsies de moelle osseuse, pour mesurer leur nombre,
leur surface et la distribution de leurs tailles.

Doc de cadrage du projet : https://claude.ai/artifact/R4Bi9uKyAouwUfYSzESBuU

## Par où commencer

Lire les notebooks dans l'ordre (ils sont fournis avec leurs sorties) :

| Notebook | Contenu |
| --- | --- |
| `notebooks/01_exploration_donnees.ipynb` | Ce que sont les masques, doublons, deux échelles, split par lame |
| `notebooks/02_baselines.ipynb` | StarDist H&E brut, baseline classique (seuillage + watershed), modèle du labo |
| `notebooks/03_finetuning_stardist.ipynb` | Fine-tuning de StarDist vs from scratch, courbes, scores sur le test |
| `notebooks/04_pavage_biologie.ipynb` | Comptage, fraction grasse, tailles, correction par pavage |

Le notebook 03 lit `results/baselines_test.json`, écrit par le notebook 02 : exécuter 02 avant 03.
`notebooks/05_colab_gpu.ipynb` sert à entraîner sur Google Colab avec un GPU.

Résumé des résultats et figures : `reports/notes_2026-11-11.md`.

Trois modèles entraînés (sur CPU, nuit du 10 au 11 novembre) sont fournis à part dans `models/`
(non versionné : à se passer par clé USB ou Drive). Sur le test par lame, sans les 2 crops non
annotés : from scratch F1@0.5 = 0.921, fine-tuné H&E 0.917, fine-tuné sans réduction ndpi 0.895,
baseline classique 0.674.

## Structure

```
.
├── data/                # données du labo (NON versionnées, voir plus bas)
├── envs/                # environnements conda (StarDist / Cellpose 3)
├── models/              # modèles entraînés (NON versionnés, à partager à part)
├── notebooks/           # notebooks 01 à 04
├── scripts/
│   ├── smoke_stardist.py      # test d'installation
│   ├── train_stardist.py      # entraînement (fine-tuning ou from scratch)
│   └── evaluate_stardist.py   # évaluation d'un modèle entraîné sur le test
├── src/adipocytes/      # code partagé
│   ├── data.py          # chargement, suppression des doublons, split par lame, échelle
│   ├── evaluate.py      # IoU pixel, appariement par instance (F1), métriques biologiques
│   ├── baselines.py     # baseline classique seuillage + watershed
│   ├── pavage.py        # estimation du nombre d'adipocytes dans les amas
│   └── viz.py           # couleurs aléatoires par instance, contours
├── results/             # sorties générées (NON versionnées)
└── reports/             # rapport final et figures retenues
```

## Installation

Avec [Miniforge](https://github.com/conda-forge/miniforge), dans le Miniforge Prompt :

```bash
conda env create -f envs/environment-stardist.yml    # StarDist + TensorFlow
conda env create -f envs/environment-cellpose3.yml   # Cellpose 3 (cyto3) + PyTorch
```

Puis `conda activate stardist` ou `conda activate cellpose3` selon l'outil.
Si l'environnement `stardist` a été créé à la main, ajouter : `pip install scikit-image scipy`.

**Windows :** au premier `StarDist2D.from_pretrained(...)`, si l'erreur `WinError 1314`
apparaît, copier `C:\Users\<vous>\.keras\models\StarDist2D\2D_versatile_he\2D_versatile_he_extracted`
dans le même dossier sous le nom `2D_versatile_he`, puis relancer.

## Données

Les images ne sont **jamais** poussées sur GitHub (volumineuses, et propriété du labo).
Chaque membre place sa copie locale dans `data/` (ou `data 2/`, les deux sont reconnus) :

```
data/ground_truth_round_2/
├── train/{images,masks}/                  # 263 fichiers = 130 crops uniques
└── test/{images,masks,labels,QC-Results}/ # 29 fichiers = 15 crops uniques
```

À savoir (détails dans le notebook 01) :
* les **masques** sont des images d'instances `uint16` (0 = fond, k = adipocyte k) : ils
  paraissent noirs dans une visionneuse, c'est normal ;
* presque chaque crop existe **en double** (nom UUID + nom d'origine) ;
* `test/labels` contient les **prédictions** du modèle du labo, pas la vérité terrain ;
* deux sources : lames numérotées (adipocytes ~24 px) et lames `H18….ndpi` (~94 px),
  réduites d'un facteur 4 ;
* les lames du test du labo sont aussi dans son train : on refait un **split par lame**
  (`split_by_slide`, graine 42 : 23 lames train, 6 val, 7 test) ;
* 2 crops de la lame `H1812563` sont remplis d'adipocytes mais ont un masque vide (annotation
  manquante) : ils sont listés dans `MISSING_ANNOTATION`, exclus de l'entraînement, et les
  scores de test sont donnés avec et sans eux.

## Entraîner et évaluer

```bash
conda activate stardist
python scripts/train_stardist.py --init he --epochs 150 --steps 100       # fine-tuning (~1 h sur CPU)
python scripts/train_stardist.py --init scratch --epochs 150 --steps 100  # from scratch
python scripts/evaluate_stardist.py stardist_he_e150                     # (ré)évaluer un modèle
```

Sur Google Colab avec un GPU, c'est 10 à 30 fois plus rapide (instructions dans le notebook 03).

## Comparaison StarDist / Cellpose 2, avec et sans augmentation (27 nov. 2026)

Split d'Alexandra : test = les 15 crops d'origine du dossier test du labo (jamais augmentés) ;
train / val = les autres crops (98 / 31 annotés). Toutes les images sont à l'échelle harmonisée
(ndpi x0.25, adipocytes ~24 px ; Cellpose reçoit `diameter=24`).

```bash
conda activate stardist
python scripts/generate_augmentations.py   # x5 : 490 images train + 155 val, ~20 min (graine 42)
python scripts/baseline_classical.py
python scripts/train_stardist.py --init he --epochs 60 --onthefly none --name sd_he_noaug
python scripts/train_stardist.py --init he --epochs 60 --onthefly none --augmented --name sd_he_aug
python scripts/eval_per_source.py --tool stardist sd_he_noaug sd_he_aug

conda env create -f envs/environment-cellpose2.yml   # une fois
conda activate cellpose2
python scripts/cellpose2.py --mode zeroshot
python scripts/cellpose2.py --mode finetune --name cp2_noaug
python scripts/cellpose2.py --mode finetune --augmented --lowmem --name cp2_aug
python scripts/eval_per_source.py --tool cellpose cyto2 cp2_noaug cp2_aug

conda activate stardist
python scripts/plot_comparison.py          # -> reports/figures/comparison_*.png
```

* **Augmentation** (`augment_chain`) : chaque image = 1 à 3 transformations tirées au hasard parmi
  ajout d'adipocytes (copier-coller guidé par les noyaux, jusqu'à 10), effacement de membranes,
  changement de couleur, flou, rotation/symétrie. Images de train faites uniquement à partir du
  train, images de val uniquement à partir de la val. Tailles du copier-coller adaptées au type
  d'image (`size_scale`), noyaux détectés sur l'image agrandie x4 pour les lames numérotées.
* **Même budget** pour « avec » et « sans » : StarDist 60 epochs x 100 itérations ; Cellpose 2
  5 220 images vues (60 epochs sur 87 images, ou 10 epochs sur 522).
* **« Sans augmentation »** = aucune, même pas les rotations à la volée (`--onthefly none`).
  Cellpose 2 applique toujours ses propres rotations / redimensionnements aléatoires.

| Test (14 crops annotés, 592 adipocytes) | F1@0.5 [IC 95 %] | IoU pixel | IoU des paires | erreur de comptage |
| --- | --- | --- | --- | --- |
| Seuillage + watershed | 0.662 [0.44, 0.77] | 0.386 | 0.879 | 28.6 |
| Cellpose 2 cyto2 sans entraînement | 0.847 [0.76, 0.88] | 0.510 | 0.871 | 5.9 |
| StarDist fine-tuné, sans augmentation | 0.916 [0.87, 0.94] | 0.729 | 0.913 | 3.1 |
| StarDist fine-tuné, avec augmentation | 0.911 [0.86, 0.93] | 0.743 | 0.904 | 3.8 |
| Cellpose 2 fine-tuné, sans augmentation | 0.912 [0.84, 0.94] | **0.793** | 0.919 | 3.3 |
| Cellpose 2 fine-tuné, avec augmentation | **0.919** [0.85, 0.95] | 0.740 | 0.919 | **2.6** |

Aucune différence entre les 4 modèles fine-tunés n'est significative (les intervalles bootstrap
appariés des différences contiennent 0). L'augmentation aide sur les lames numérotées et
pénalise les lames ndpi (StarDist F1 ndpi 0.89 -> 0.82). Détails et figures :
`reports/figures/comparison_*.png`.

### Test de robustesse (28 nov.) : les modèles généralisent-ils à des images perturbées ?

`scripts/robustness_test.py` crée, uniquement pour ce test, des copies perturbées des 14 crops de
test (graine 7, donneurs du copier-coller pris parmi les autres crops de test) et y évalue tous
les modèles : la même chaîne qu'à l'entraînement (x5), chaque transformation seule (x2) et 4
perturbations jamais vues à l'entraînement (x2). Intervalles à 95 % par bootstrap sur les crops
d'origine. Figure : `reports/figures/robustness.png`.

| F1@0.5 sur le test perturbé | StarDist sans / avec aug. | Cellpose 2 sans / avec aug. |
| --- | --- | --- |
| crops d'origine | 0.916 / 0.911 | 0.912 / 0.919 |
| même chaîne qu'à l'entraînement | 0.911 / 0.914 | 0.912 / 0.923 |
| flou (comme à l'entraînement) | 0.914 / 0.901 | 0.854 / **0.911** |
| flou fort (jamais vu) | 0.794 / **0.871** | 0.611 / **0.842** |
| couleur très différente (jamais vue) | 0.811 / **0.886** | 0.907 / 0.907 |
| compression JPEG (jamais vue) | 0.726 / **0.803** | **0.785** / 0.739 |
| bruit gaussien (jamais vu) | 0.558 / 0.570 | 0.840 / 0.825 |

L'augmentation ne change pas le score sur des images propres, mais rend les modèles plus
robustes au flou et (pour StarDist) aux changements de coloration, y compris au-delà de
l'intensité vue à l'entraînement. Elle n'aide pas contre le bruit (absent de l'augmentation) et
pénalise Cellpose 2 sur le JPEG.

```bash
conda activate stardist
python scripts/robustness_test.py generate
python scripts/robustness_test.py evaluate --tool baseline
python scripts/robustness_test.py evaluate --tool stardist sd_he_noaug sd_he_aug
conda activate cellpose2
python scripts/robustness_test.py evaluate --tool cellpose cyto2 cp2_noaug cp2_aug
conda activate stardist
python scripts/robustness_test.py plot
```

## Test rapide de l'installation

```bash
python scripts/smoke_stardist.py chemin/vers/crop.tif results/sortie.png
```

## Règles d'équipe

- Une branche par tâche (`git switch -c baseline-cellpose`), puis pull request vers `main`.
- Pas de données, de modèles entraînés ni de gros fichiers dans le dépôt.
- Les notebooks : vider les sorties avant de committer si elles sont lourdes.
- Split train/val/test **par lame/patient**, jamais par crop.
- Les hyperparamètres se choisissent sur la validation ; le test ne sert qu'à la fin.
