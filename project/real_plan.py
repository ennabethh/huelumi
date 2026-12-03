"""Convert a real floor plan image (e.g. a BTO brochure plan) into a 128x128 material mask.

    python real_plan.py plan.png --out plan_mask.png

Heuristic: dark pixels are walls; wall *thickness* decides the material
(thick = reinforced concrete / shelter, medium = brick, thin = drywall).
Writes an editable colour PNG (white air, light grey drywall, dark grey brick, black
concrete): fix it in any paint program, then load it with load_mask_png().
"""
import argparse
import numpy as np
import cv2

PALETTE = np.array([[255, 255, 255], [190, 190, 190], [110, 110, 110], [0, 0, 0]], np.uint8)


def image_to_material(img, size=128, dark_thresh=None, min_blob_frac=0.0005,
                      concrete_cells=2.5, brick_cells=1.5):
    """img: BGR or grey uint8. Thickness thresholds are in output cells (1 cell = 0.1 m when the
    plan spans ~12.8 m): >= 0.25 m thick -> concrete, >= 0.15 m -> brick, thinner -> drywall."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # pad to square so the plan is not distorted
    H, W = g.shape; S = max(H, W)
    sq = np.full((S, S), 255, np.uint8); sq[(S - H) // 2:(S - H) // 2 + H, (S - W) // 2:(S - W) // 2 + W] = g
    if dark_thresh is None:
        _, walls = cv2.threshold(sq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        walls = ((sq < dark_thresh) * 255).astype(np.uint8)
    # drop text, furniture symbols, dimension ticks: small connected components
    n, lab, stats, _ = cv2.connectedComponentsWithStats(walls, 8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_blob_frac * S * S
    walls = keep[lab]
    # thickness classes by morphological opening with square kernels
    def survives(cells):
        k = max(int(round(cells * S / size)), 1)
        return cv2.morphologyEx(walls.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)
    conc, brick = survives(concrete_cells) & walls, survives(brick_cells) & walls
    # downsample per class with area coverage so thin walls are not lost
    mat = np.zeros((size, size), np.uint8)
    for code, mask in [(1, walls), (2, brick), (3, conc)]:
        cov = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        mat[cov > 0.2] = code
    return mat


def save_mask_png(mat, path, scale=4):
    cv2.imwrite(path, cv2.resize(PALETTE[mat], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))


def load_mask_png(path, size=128):
    rgb = cv2.resize(cv2.imread(path), (size, size), interpolation=cv2.INTER_NEAREST).astype(int)
    d = ((rgb[:, :, None, :] - PALETTE[None, None].astype(int)) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--out", default="plan_mask.png")
    ap.add_argument("--thresh", type=int, default=None, help="grey level below which = wall (default Otsu)")
    a = ap.parse_args()
    mat = image_to_material(cv2.imread(a.image), dark_thresh=a.thresh)
    save_mask_png(mat, a.out)
    np.save(a.out.rsplit(".", 1)[0] + ".npy", mat)
    print("material counts (air, drywall, brick, concrete):", np.bincount(mat.ravel(), minlength=4))
