import numpy as np

from .evaluate import match, object_ids

BLUE, ORANGE, GREY, DARK_GREY = "#257de0", "#f47230", "#9c9c9c", "#666666"
TEXT, TEXT2 = "#191919", "#666666"
TP_COLOR, FP_COLOR, FN_COLOR, GT_COLOR = "#00b894", "#dc3c3d", "#f2a600", "#0b0b0b"

# method -> (label, colour, filled marker = reference or trained with augmentation)
METHODS = {"threshold": ("Threshold + watershed", DARK_GREY, True),
           "cyto2": ("Cellpose 2, no training", GREY, True),
           "sd_he_noaug": ("StarDist, without aug.", BLUE, False),
           "sd_he_aug": ("StarDist, with aug.", BLUE, True),
           "cp2_noaug": ("Cellpose 2, without aug.", ORANGE, False),
           "cp2_aug": ("Cellpose 2, with aug.", ORANGE, True)}


def style(ax):
    """Light axes: no top / right spines, grey ticks, horizontal grid.

    Returns:
        None; modifies the axes.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def show_instances(ax, image, labels, alpha=0.55, title=None):
    """Image with each object filled with a random colour.

    Returns:
        None; draws on the axes.
    """
    from matplotlib.colors import ListedColormap
    colours = ListedColormap(np.random.default_rng(3).uniform(0.25, 1.0, size=(2048, 3)))
    ax.imshow(image)
    ax.imshow(np.ma.masked_where(labels == 0, labels % 2048), cmap=colours, alpha=alpha,
              interpolation="nearest", vmin=0, vmax=2047)
    ax.set_title(title or f"{len(object_ids(labels))} objects")
    ax.axis("off")


def outlines(labels, ids=None, window=None):
    """Vector outline (x, y) of each object, sharp at any zoom. ids: only these objects;
    window = (row0, row1, col0, col1): only objects that touch it.

    Returns:
        A list of contour coordinate arrays.
    """
    from skimage.measure import find_contours, regionprops
    out = []
    for r in regionprops(labels):
        r0, c0, r1, c1 = r.bbox
        if (ids is not None and r.label not in ids) or (
                window is not None and (r1 < window[0] or r0 > window[1] or c1 < window[2] or c0 > window[3])):
            continue
        out += [np.c_[c[:, 1] + c0 - 1, c[:, 0] + r0 - 1] for c in find_contours(np.pad(r.image, 1).astype(float), 0.5)]
    return out


def _frame(ax, shape, window):
    """Set the displayed image window and hide axes decoration.

    Returns:
        None; modifies the axes.
    """
    r0, r1, c0, c1 = window or (0, shape[0], 0, shape[1])
    ax.set_xlim(c0 - 0.5, c1 - 0.5)
    ax.set_ylim(r1 - 0.5, r0 - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def show_ground_truth(ax, image, gt, window=None, lw=0.7):
    """Colour image with the outline of every annotated adipocyte.

    Returns:
        None; draws on the axes.
    """
    from matplotlib.collections import LineCollection
    ax.imshow(image, interpolation="lanczos")
    ax.add_collection(LineCollection(outlines(gt, window=window), colors=GT_COLOR, linewidths=lw))
    _frame(ax, gt.shape, window)


def show_outcomes(ax, image, gt, pred, window=None, lw=0.8):
    """Prediction on the image in grey: correct adipocytes (aqua outline), false detections
    (red outline), missed adipocytes (amber fill). Returns (TP, FP, FN) on the whole crop.

    Returns:
        The numbers of true positives, false positives and false negatives.
    """
    from matplotlib.collections import LineCollection
    from skimage.color import rgb2gray
    pairs = match(gt, pred)
    tp = {p for _, p, _ in pairs}
    fp = set(object_ids(pred)) - tp
    fn = set(object_ids(gt)) - {g for g, _, _ in pairs}
    ax.imshow(0.35 + 0.65 * rgb2gray(image), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    fill = np.zeros(gt.shape + (4,))
    fill[np.isin(gt, list(fn))] = (0.95, 0.65, 0.0, 0.45)
    ax.imshow(fill, interpolation="nearest")
    ax.add_collection(LineCollection(outlines(gt, fn, window), colors=FN_COLOR, linewidths=lw))
    ax.add_collection(LineCollection(outlines(pred, tp, window), colors=TP_COLOR, linewidths=lw))
    ax.add_collection(LineCollection(outlines(pred, fp, window), colors=FP_COLOR, linewidths=1.3 * lw))
    _frame(ax, gt.shape, window)
    return len(tp), len(fp), len(fn)


def outcome_legend(fig, y=0.0, fontsize=8):
    """Add the segmentation outcome legend to a figure.

    Returns:
        None; modifies the figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=GT_COLOR, lw=1.2, label="ground truth"),
               Line2D([], [], color=TP_COLOR, lw=1.6, label="correct (TP, IoU $\\geq$ 0.5)"),
               Line2D([], [], color=FP_COLOR, lw=2.0, label="false detection (FP)"),
               Patch(facecolor=(0.95, 0.65, 0.0, 0.45), edgecolor=FN_COLOR, label="missed adipocyte (FN)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=fontsize,
               bbox_to_anchor=(0.5, y), handlelength=1.6, columnspacing=1.4)
