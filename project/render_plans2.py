"""Draw generated homes of every type in several drawing styles (for testing the plan reader).
python render_plans2.py OUTDIR  ->  OUTDIR/h*.png + truth.json"""
import json, sys, numpy as np
from PIL import Image, ImageDraw, ImageFilter
from homes import generate_home, KINDS
out = sys.argv[1]; K = 7
STYLES = ["classic", "outline", "colour", "blueprint", "grey", "wood"]
FLOORS = [(250, 236, 214), (226, 240, 250), (238, 246, 226), (250, 228, 230), (240, 236, 250), (255, 248, 220)]
truth = []
n = 0
for kind in KINDS + ["hdb"]:
    for j, style in enumerate(STYLES):
        rng = np.random.default_rng(9000 + n)
        m, foot, meta = generate_home(rng, kind)
        H, W = m.shape
        bg = (24, 62, 120) if style == "blueprint" else (255, 255, 255)
        fg = (235, 242, 255) if style == "blueprint" else (30, 30, 34)
        im = Image.new("RGB", (W * K, H * K), bg); d = ImageDraw.Draw(im)
        lab = None
        if style in ("colour", "wood"):           # coloured / wood floors under the rooms
            for l in meta["labels"]:
                pass
            air = (m == 0) & foot
            ys, xs = np.nonzero(air)
            # colour each room by nearest label
            L = np.array([[l["x"], l["y"]] for l in meta["labels"]])
            idx = np.argmin((xs[:, None] - L[None, :, 0]) ** 2 + (ys[:, None] - L[None, :, 1]) ** 2, 1)
            for y, x, k in zip(ys, xs, idx):
                c = FLOORS[k % len(FLOORS)] if style == "colour" else (214, 178, 132) if "bed" in meta["labels"][k]["name"].lower() else (232, 226, 216)
                d.rectangle([x * K, y * K, x * K + K - 1, y * K + K - 1], fill=c)
            if style == "wood":
                for y in range(0, H * K, 5):
                    for x0 in range(0, W * K, 60):
                        if foot[min(H - 1, y // K), min(W - 1, x0 // K)] and m[min(H - 1, y // K), min(W - 1, x0 // K)] == 0:
                            d.line([x0, y, x0 + 50, y], fill=(190, 150, 105), width=1)
        for y in range(H):
            for x in range(W):
                v = m[y, x]
                if v == 0: continue
                box = [x * K, y * K, x * K + K - 1, y * K + K - 1]
                if style == "outline":
                    # hollow walls: outline only where the neighbour is air
                    for dx, dy, ln in ((1, 0, [box[2], box[1], box[2], box[3]]), (-1, 0, [box[0], box[1], box[0], box[3]]), (0, 1, [box[0], box[3], box[2], box[3]]), (0, -1, [box[0], box[1], box[2], box[1]])):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < H and 0 <= xx < W and m[yy, xx] == 0: d.line(ln, fill=fg, width=2)
                    if v == 3: d.rectangle(box, fill=(70, 70, 76))
                elif style == "grey":
                    d.rectangle(box, fill=(110, 110, 116) if v < 3 else (60, 60, 66))
                elif style == "blueprint":
                    d.rectangle(box, fill=fg)
                else:
                    d.rectangle(box, fill=(25, 25, 30) if v == 3 else (60, 58, 64) if v == 2 else (90, 88, 96))
        for dd in meta["doors"]:
            (hx, hy), (tx, ty), (ox, oy) = dd["hinge"], dd["tip"], dd["open"]
            P = lambda a, b: ((a + .5) * K, (b + .5) * K)
            r = np.hypot(tx - hx, ty - hy) * K
            d.line([P(hx, hy), P(ox, oy)], fill=fg, width=2)
            a0 = np.degrees(np.arctan2(ty - hy, tx - hx)); a1 = np.degrees(np.arctan2(oy - hy, ox - hx))
            da = (a1 - a0 + 180) % 360 - 180
            lo, hi = (a0, a0 + da) if da > 0 else (a0 + da, a0)
            cx, cy = P(hx, hy); d.arc([cx - r, cy - r, cx + r, cy + r], lo, hi, fill=fg, width=1)
        for l in meta["labels"]:
            cx, cy = l["x"] * K, l["y"] * K
            d.text((cx - 3 * len(l["name"]), cy - 4), l["name"].upper(), fill=fg)
        if style in ("grey", "blueprint"): im = im.filter(ImageFilter.GaussianBlur(0.6))
        im.save(f"{out}/h{n}.png")
        e = meta["entrance"]
        truth.append({"file": f"h{n}.png", "kind": kind, "style": style, "px_m": meta["px_m"], "entrance": [e["x"], e["y"]],
                      "walls": np.packbits(m > 0).tolist()})
        n += 1
json.dump(truth, open(f"{out}/truth.json", "w"))
print(n)
