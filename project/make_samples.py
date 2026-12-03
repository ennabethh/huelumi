"""Pick realistic sample homes (HDB and every other home type) for the web app -> web/samples.json"""
import json, base64
import numpy as np
from floorplan import generate_hdb
from homes import generate_home, generate_storeys

def rle(m):
    f = m.ravel(); out = bytearray(); i = 0
    while i < f.size:
        v = int(f[i]); n = 1
        while i + n < f.size and f[i + n] == v and n < 63: n += 1
        out.append((v << 6) | n); i += n
    return base64.urlsafe_b64encode(bytes(out)).decode().rstrip("=")

C2 = ["Living and dining", "Kitchen", "Master bedroom", "Bedroom 2", "Master bath", "Bathroom", "Balcony", "Utility"]
C4 = ["Living and dining", "Kitchen", "Master bedroom", "Bedroom 2", "Bedroom 3", "Bedroom 4", "Master bath", "Bathroom", "Bathroom 3", "Household shelter", "Balcony", "Utility"]
want = [  # (kind, name, group[, slab dB])
    ("cca", "Community Care Apartment", "HDB"), ("1-room", "1-room rental", "HDB"), ("2-room-flexi", "2-room Flexi", "HDB"),
    (3, "3-room", "HDB"), (4, "4-room", "HDB"), (5, "5-room", "HDB"), ("3gen", "3Gen", "HDB"), ("executive", "Executive flat", "HDB"),
    (("maisonette", 2), "Executive maisonette · 2 levels", "HDB"), ("jumbo", "Jumbo flat", "HDB"), (("hdb-terrace", 2), "HDB terrace · 2 levels", "HDB"),
    ("shoebox", "Shoebox", "Condo and apartment"), ("studio", "Studio", "Condo and apartment"),
    ({"kind": "condo", "dims": (10, 8), "want": C2}, "Condo · 2-bed", "Condo and apartment"),
    ({"kind": "condo", "dims": (15, 11), "want": C4}, "Condo · 4-bed", "Condo and apartment"),
    ("ec", "Executive condo", "Condo and apartment"), ("dual-key", "Dual-key", "Condo and apartment"),
    (("loft", 2), "Loft · 2 levels", "Condo and apartment"), (("penthouse", 3), "Penthouse · 3 levels", "Condo and apartment"),
    ("walk-up", "Walk-up", "Condo and apartment"), ("odd-shape", "Odd-shaped unit", "Condo and apartment"),
    (("terrace", 3), "Inter-terrace · 3 levels", "Landed"), (("corner-terrace", 3), "Corner terrace · 3 levels", "Landed"),
    (("cluster", 3), "Cluster house · 3 levels", "Landed"), (("semi-d", 3), "Semi-D · 3 levels", "Landed"),
    (("bungalow", 2), "Bungalow · 2 levels", "Landed"), (("gcb", 2), "Good Class Bungalow · 2 levels", "Landed"),
    (("black-white", 2), "Black-and-white · 2 levels", "Landed", 6), (("shophouse", 3), "Conservation shophouse · 3 levels", "Landed", 6),
]
MINROOMS = {"condo": 6, "terrace": 5, "semi-d": 6, "bungalow": 11, "walk-up": 5, "shophouse": 5, "studio": 2, "maisonette": 5, "odd-shape": 5}
r = lambda v: round(float(v), 1)
def floor_json(m, meta, sx, sy):
    m = np.roll(np.roll(m, sy, 0), sx, 1)
    e = meta["entrance"]
    o = {"plan": rle(m), "entrance": [r(e["x"] + sx), r(e["y"] + sy), r(e["dx"]), r(e["dy"])] if e else None,
         "doors": [[r(c + (sx if j % 2 == 0 else sy)) for k in ("hinge", "tip", "open") for j, c in enumerate(d[k])] for d in meta["doors"]],
         "labels": [[l["name"], r(l["x"] + sx), r(l["y"] + sy)] for l in meta["labels"]]}
    return o
def centre(ms):
    ys, xs = np.nonzero(np.any(np.stack(ms) > 0, 0))
    return int(round((127 - xs.max() - xs.min()) / 2)), int(round((127 - ys.max() - ys.min()) / 2))

used, out = set(), []
for kind, name, group, *slab in want:
    for s in range(1000, 5000):
        if s in used: continue
        if isinstance(kind, tuple):          # multi-storey home
            fl = generate_storeys(np.random.default_rng(s), kind[0], kind[1])
            if fl[0][2]["entrance"].get("none") or any(len(f[2]["labels"]) < 4 for f in fl): continue
            if any(len({l["name"] for l in f[2]["labels"]}) < len(f[2]["labels"]) for f in fl): continue
            used.add(s); sx, sy = centre([f[0] for f in fl])
            out.append({"name": name, "group": group, **({"slab": slab[0]} if slab else {}), "seed": s, "pxm": fl[0][2]["px_m"], "floors": [floor_json(m, meta, sx, sy) for m, f, meta in fl]})
            break
        if isinstance(kind, dict):
            m, f, meta = generate_home(np.random.default_rng(s), kind["kind"], cells=112, dims=kind["dims"], want_in=kind["want"])
            if meta["entrance"].get("none") or len(meta["labels"]) < len(kind["want"]) - 1: continue
            if len({l["name"] for l in meta["labels"]}) < len(meta["labels"]): continue
        elif isinstance(kind, int):
            m, f, meta = generate_hdb(np.random.default_rng(s), rooms=kind); meta["px_m"] = 0.1
        else:
            m, f, meta = generate_home(np.random.default_rng(s), kind, cells=112)
            if len(meta["labels"]) < MINROOMS.get(kind, 2) or meta["entrance"].get("none"): continue
            if len({l["name"] for l in meta["labels"]}) < len(meta["labels"]): continue
        used.add(s); sx, sy = centre([m])
        out.append({"name": name, "group": group, "seed": s, "pxm": meta["px_m"], **floor_json(m, meta, sx, sy)})
        break
json.dump(out, open("web/samples.json", "w"), separators=(",", ":"))
print([(o["name"], o["seed"]) for o in out], len(json.dumps(out)) // 1024, "KB")
