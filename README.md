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
