"""Ground-truth 'teacher': vectorised COST-231 multi-wall path-loss model.

RSS(p) = P_tx - [FSPL(1 m) + 10 n log10(d)] - sum of wall losses crossed on the line router -> p

n = 3.0 is the usual indoor log-distance exponent (n = 2 is pure free space, which is too
optimistic inside a flat full of furniture and people).

One ray is cast from the router to *every* pixel (a 'ray per receiver'), so there are
no gaps between rays far from the router, which is what happens with a fixed fan of
360 rays (at 9 m their spacing is ~1.6 px).  Each wall is counted once per crossing,
not once per pixel, so thick walls are not over-penalised.
"""
import numpy as np

FREQ_MHZ = {"2.4GHz": 2400.0, "5GHz": 5200.0}
# loss in dB per wall crossing for materials 0..3
WALL_LOSS = {"2.4GHz": np.array([0.0, 3.0, 6.0, 18.0]),
             "5GHz":   np.array([0.0, 4.0, 10.0, 25.0])}
DBM_MIN, DBM_MAX = -90.0, -30.0
PX_M = 0.1  # metres per pixel


def path_loss_db(d_m, f_mhz, n=3.0):
    fspl_1m = 20 * np.log10(f_mhz) - 27.55          # free-space loss at 1 m (40 dB @ 2.4 GHz)
    return fspl_1m + 10 * n * np.log10(d_m)


def simulate(material, router_xy, band="2.4GHz", tx_dbm=20.0, n=3.0, px_m=PX_M, step=0.5, clip=True):
    """material: uint8 [H,W] codes 0..3; router_xy: (x, y) pixels. Returns float32 dBm [H,W]."""
    H, W = material.shape
    rx, ry = float(router_xy[0]), float(router_xy[1])
    ys, xs = np.mgrid[0:H, 0:W]
    dx = (xs - rx).ravel().astype(np.float32)
    dy = (ys - ry).ravel().astype(np.float32)
    dist = np.hypot(dx, dy)

    K = int(np.ceil(dist.max() / step)) + 1              # samples per ray, <= step px apart
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[:, None]
    ix = np.clip(np.rint(rx + t * dx), 0, W - 1).astype(np.int16)
    iy = np.clip(np.rint(ry + t * dy), 0, H - 1).astype(np.int16)
    mats = material[iy, ix]                               # [K, H*W] material along each ray

    entered = (mats[1:] != mats[:-1]) & (mats[1:] > 0)    # stepped into a new wall
    wall_db = (WALL_LOSS[band][mats[1:]] * entered).sum(0)

    d_m = np.maximum(dist * px_m, 0.3)
    rss = tx_dbm - path_loss_db(d_m, FREQ_MHZ[band], n) - wall_db
    rss = rss.reshape(H, W).astype(np.float32)
    return np.clip(rss, DBM_MIN, DBM_MAX) if clip else rss
