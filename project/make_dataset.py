"""Build the synthetic dataset: python make_dataset.py --n 5000 --out data/wifi_5000.npz"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np
from floorplan import generate_floorplan, generate_hdb, random_router
from physics import simulate


STYLE = "classic"


def one(seed):
    rng = np.random.default_rng(seed)
    if STYLE == "hdb":
        m, foot, _ = generate_hdb(rng)
    elif STYLE == "homes":
        from homes import generate_home, KINDS
        kinds = KINDS + ["hdb", "hdb"]
        m, foot, _ = generate_home(rng, kinds[seed % len(kinds)])
    else:
        m, foot = generate_floorplan(rng, style=STYLE)
    r = random_router(rng, m, foot)
    return m, np.array(r, np.int16), simulate(m, r).astype(np.float16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/wifi_5000.npz")
    ap.add_argument("--style", default="classic", choices=["classic", "dense", "hdb", "homes"])
    a = ap.parse_args()
    STYLE = a.style
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    with Pool() as p:
        res = p.map(one, range(a.seed, a.seed + a.n), chunksize=16)
    mats, routers, heat = map(np.stack, zip(*res))
    np.savez_compressed(a.out, material=mats, router=routers, heatmap=heat)
    print(f"{a.n} samples in {time.time()-t0:.1f}s -> {a.out}  "
          f"(dBm range {heat.min():.0f}..{heat.max():.0f})")
