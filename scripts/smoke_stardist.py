import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # masque les messages d'info de TensorFlow

import sys, numpy as np, tifffile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from csbdeep.utils import normalize
from stardist.models import StarDist2D
from stardist.plot import random_label_cmap

img = tifffile.imread(sys.argv[1])                 # (512, 512, 3) uint8 RGB
model = StarDist2D.from_pretrained("2D_versatile_he")
x = normalize(img, 1, 99.8, axis=(0, 1))           # normalisation par percentiles

prob, dist = model.predict(x)                      # sorties brutes du U-Net
print("prob :", prob.shape, "| dist :", dist.shape)

labels, details = model.predict_instances(x)       # seuil + NMS -> instances
print(labels.max(), "objets détectés")

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(img)
ax[1].imshow(prob, cmap="magma")
ax[2].imshow(img)
ax[2].imshow(np.ma.masked_where(labels == 0, labels), cmap=random_label_cmap(), alpha=0.6)
for a in ax: a.axis("off")
plt.savefig(sys.argv[2], dpi=110)