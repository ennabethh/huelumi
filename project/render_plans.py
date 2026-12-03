"""Draw synthetic HDB flats like brochure floor plans (for testing the plan reader)."""
import json, sys, numpy as np
from PIL import Image, ImageDraw
from floorplan import generate_hdb
out = sys.argv[1]; K = 7
truth = []
for s in range(20):
    rng = np.random.default_rng(5000 + s)
    m, foot, meta = generate_hdb(rng)
    H, W = m.shape
    im = Image.new("L", (W * K, H * K), 255); d = ImageDraw.Draw(im)
    ys, xs = np.nonzero(foot)
    e = meta["entrance"]; ex, ey = int(round(e["x"])), int(round(e["y"]))
    m = m.copy(); box = m[max(ey - 5, 0):ey + 6, max(ex - 5, 0):ex + 6]; box[box == 2] = 0   # front door = open gap + swing
    ext = np.zeros_like(foot)
    ext[ys.min():ys.min() + 4, :] = ext[ys.max() - 3:ys.max() + 1, :] = True
    ext[:, xs.min():xs.min() + 4] = ext[:, xs.max() - 3:xs.max() + 1] = True
    for y in range(H):
        for x in range(W):
            v = m[y, x]
            if v == 0: continue
            if v == 2 and ext[y, x]:      # window: thin glazing lines
                continue
            d.rectangle([x * K, y * K, x * K + K - 1, y * K + K - 1], fill=25 if v == 3 else 60 if v == 2 else 90)
    # windows: outline + two glazing lines along the wall
    wy, wx = np.nonzero((m == 2) & ext)
    for y, x in zip(wy, wx):
        X, Y = x * K, y * K
        horiz = (y < ys.min() + 4) or (y > ys.max() - 4)
        if horiz:
            for f in (0, .45, .55, 1): d.line([X, Y + f * (K - 1), X + K, Y + f * (K - 1)], fill=40, width=1)
        else:
            for f in (0, .45, .55, 1): d.line([X + f * (K - 1), Y, X + f * (K - 1), Y + K], fill=40, width=1)
    # entrance: clear the leaf fill, draw door leaf + swing
    e = meta["entrance"]
    for dd in meta["doors"]:
        (hx, hy), (tx, ty), (ox, oy) = dd["hinge"], dd["tip"], dd["open"]
        P = lambda a, b: ((a + .5) * K, (b + .5) * K)
        r = np.hypot(tx - hx, ty - hy) * K
        d.line([P(hx, hy), P(ox, oy)], fill=30, width=2)
        a0 = np.degrees(np.arctan2(ty - hy, tx - hx)); a1 = np.degrees(np.arctan2(oy - hy, ox - hx))
        da = (a1 - a0 + 180) % 360 - 180
        lo, hi = (a0, a0 + da) if da > 0 else (a0 + da, a0)
        cx, cy = P(hx, hy); d.arc([cx - r, cy - r, cx + r, cy + r], lo, hi, fill=60, width=1)
    # door leaves drawn as cells in m: erase closed-leaf cells (drawings show the gap + swing instead)
    # furniture + text
    for l in meta["labels"]:
        cx, cy = l["x"] * K, l["y"] * K
        d.text((cx - 3 * len(l["name"]), cy - 4), l["name"].upper(), fill=70)
        if "bedroom" in l["name"].lower():
            d.rectangle([cx - 60, cy + 12, cx + 40, cy + 70], outline=110)
    im.save(f"{out}/p{s}.png")
    truth.append({"file": f"p{s}.png", "entrance": [e["x"], e["y"]], "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
json.dump(truth, open(f"{out}/truth.json", "w"))
print(len(truth))
