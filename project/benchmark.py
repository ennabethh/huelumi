"""Speed vs accuracy benchmark:  python benchmark.py --weights wifi_unet.pth"""
import argparse, json, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from floorplan import generate_floorplan, random_router
from physics import simulate
from model import load_model, make_input, target_to_dbm


def timeit(fn, reps):
    fn()                                                   # warm-up
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1000


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="wifi_unet.pth")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1_000_000)   # far from training seeds -> unseen layouts
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    # fresh, never-seen layouts
    rng = np.random.default_rng(a.seed)
    mats, routers, gts, foots = [], [], [], []
    for _ in range(a.n):
        m, f = generate_floorplan(rng); r = random_router(rng, m, f)
        mats.append(m); routers.append(r); foots.append(f); gts.append(simulate(m, r))
    X = torch.from_numpy(np.stack([make_input(m, r) for m, r in zip(mats, routers)]))
    gt = np.stack(gts)

    res = {}
    res["physics_ms"] = timeit(lambda: simulate(mats[0], routers[0]), 30)
    cpu = load_model(a.weights, "cpu")
    res["unet_cpu_ms_batch1"] = timeit(lambda: cpu(X[:1]), 50)
    res["unet_cpu_ms_per_map_batch64"] = timeit(lambda: cpu(X[:64]), 5) / 64
    if torch.cuda.is_available():
        g = load_model(a.weights, "cuda"); xg = X[:64].cuda()
        def run(): g(xg); torch.cuda.synchronize()
        res["unet_gpu_ms_per_map_batch64"] = timeit(run, 20) / 64

    pred = np.concatenate([target_to_dbm(cpu(X[i:i + 64]).clamp(0, 1)).numpy()[:, 0]
                           for i in range(0, a.n, 64)])
    err = np.abs(pred - gt)
    foot = np.stack(foots)
    free = np.stack([simulate(np.zeros_like(m), r) for m, r in zip(mats, routers)])
    shadow = (free - gt) >= 18                             # behind >= one concrete wall's worth of loss
    res["mae_dbm_all"] = float(err.mean())
    res["mae_dbm_inside_flat"] = float(err[foot].mean())
    res["mae_dbm_shadow_regions"] = float(err[shadow].mean())
    res["p95_abs_err_dbm"] = float(np.percentile(err, 95))
    res["speedup_cpu_batch1"] = res["physics_ms"] / res["unet_cpu_ms_batch1"]
    print(json.dumps({k: round(v, 2) for k, v in res.items()}, indent=1))
    json.dump(res, open("benchmark.json", "w"), indent=1)

    fig, ax = plt.subplots(4, 4, figsize=(13, 13))
    for row, i in enumerate(range(4)):
        ax[row, 0].imshow(mats[i], cmap="gray_r", vmin=0, vmax=3); ax[row, 0].plot(*routers[i], "r*", ms=12)
        ax[row, 1].imshow(gt[i], cmap="turbo", vmin=-90, vmax=-30)
        ax[row, 2].imshow(pred[i], cmap="turbo", vmin=-90, vmax=-30)
        im = ax[row, 3].imshow(err[i], cmap="magma", vmin=0, vmax=10)
        ax[row, 3].set_title(f"MAE {err[i].mean():.2f} dBm", fontsize=9)
    for c, t in enumerate(["floor plan", "physics (teacher)", "U-Net", "|error| dBm"]):
        ax[0, c].set_title(t if c < 3 else ax[0, 3].get_title() + "\n" + t)
    for x in ax.ravel(): x.axis("off")
    fig.colorbar(im, ax=ax[:, 3], shrink=0.5)
    plt.savefig("benchmark.png", dpi=80, bbox_inches="tight")
    print("saved benchmark.png / benchmark.json")
