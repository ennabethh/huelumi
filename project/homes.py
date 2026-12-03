"""Floor plans for many kinds of homes: condo, landed (terrace / semi-D / bungalow), walk-up,
shophouse, studio, maisonette floor and odd-shaped homes. HDB flats use floorplan.generate_hdb.

Every plan is a 128x128 grid of materials (0 air, 1 drywall/door, 2 brick/glass, 3 concrete)
at `px_m` metres per cell, plus meta: entrance, door swings, room labels, kind, px_m."""
import numpy as np
from floorplan import AIR, DRYWALL, BRICK, CONCRETE, _orient, generate_hdb

S = 128
HDB_KINDS = ["cca", "1-room", "2-room-flexi", "3gen", "executive", "jumbo"]
PRIVATE_KINDS = ["shoebox", "ec", "dual-key"]
LANDED_KINDS = ["corner-terrace", "cluster", "gcb", "black-white", "hdb-terrace"]
KINDS = HDB_KINDS + PRIVATE_KINDS + LANDED_KINDS + ["condo", "penthouse", "terrace", "semi-d", "bungalow", "walk-up", "shophouse", "studio", "maisonette", "odd-shape"]

SPEC = {   # footprint (m), bedrooms, bathrooms, extras, exterior, partition materials
    "condo":      dict(W=(9, 14), H=(7, 11), bed=(1, 4), bath=(1, 3), ext=(CONCRETE, .25), part=[(DRYWALL, .1), (DRYWALL, .1), (BRICK, .15)], glass=.6, extras=["Balcony", "Household shelter", "Utility"]),
    # HDB (public housing): reinforced-concrete shells, household shelters, light partitions in newer blocks
    "cca":          dict(W=(6, 7), H=(4.6, 5.2), bed=(1, 1), bath=(1, 1), ext=(CONCRETE, .2), part=[(DRYWALL, .1)], glass=.4, extras=[]),
    "1-room":       dict(W=(5.5, 6.5), H=(5, 5.8), bed=(0, 0), bath=(1, 1), ext=(CONCRETE, .2), part=[(BRICK, .1)], glass=.3, extras=[]),
    "2-room-flexi": dict(W=(6.5, 8), H=(5.2, 6.2), bed=(1, 1), bath=(1, 1), ext=(CONCRETE, .2), part=[(DRYWALL, .1), (BRICK, .1)], glass=.35, extras=["Service yard"], must=["Household shelter"]),
    "3gen":         dict(W=(11, 13), H=(8.8, 10), bed=(4, 4), bath=(3, 3), ext=(CONCRETE, .2), part=[(DRYWALL, .1), (BRICK, .1)], glass=.35, extras=["Service yard"], must=["Household shelter"]),
    "executive":    dict(W=(11.5, 13), H=(10, 11.5), bed=(3, 3), bath=(2, 2), ext=(CONCRETE, .2), part=[(BRICK, .1), (DRYWALL, .1)], glass=.35, extras=["Service yard", "Balcony"], must=["Household shelter", "Study"]),
    "jumbo":        dict(W=(15, 18), H=(9, 10.5), bed=(4, 5), bath=(3, 3), ext=(CONCRETE, .2), part=[(BRICK, .1), (CONCRETE, .15)], glass=.3, extras=["Service yard", "Store"], must=["Household shelter", "Kitchen 2"]),
    # private and hybrid
    "shoebox":      dict(W=(5.5, 7), H=(5.5, 7), bed=(1, 1), bath=(1, 1), ext=(CONCRETE, .2), part=[(DRYWALL, .1)], glass=.6, extras=["Balcony"]),
    "ec":           dict(W=(10, 13), H=(8.5, 11), bed=(3, 4), bath=(2, 3), ext=(CONCRETE, .2), part=[(DRYWALL, .1), (BRICK, .1)], glass=.55, extras=["Balcony", "Utility", "Study"], must=["Household shelter"]),
    "dual-key":     dict(W=(12, 15), H=(9, 11), bed=(2, 3), bath=(2, 2), ext=(CONCRETE, .2), part=[(DRYWALL, .1)], glass=.55, extras=["Balcony"], must=["Studio unit", "Studio bath", "Household shelter"]),
    # landed
    "corner-terrace": dict(W=(8, 10), H=(15, 22), bed=(1, 3), bath=(1, 2), ext=(BRICK, .25), part=[(BRICK, .15), (DRYWALL, .1)], glass=.35, extras=["Store", "Study"], must=["Stairs"], party1=True),
    "cluster":      dict(W=(6.5, 8), H=(13, 18), bed=(1, 3), bath=(1, 2), ext=(BRICK, .25), part=[(BRICK, .15), (DRYWALL, .1)], glass=.35, extras=["Store"], must=["Stairs"], party=True),
    "gcb":          dict(W=(24, 34), H=(18, 28), bed=(4, 6), bath=(4, 6), ext=(BRICK, .3), part=[(BRICK, .2), (DRYWALL, .1)], glass=.55, extras=["Study", "Family area", "Guest room", "Dry kitchen", "Helper's room", "Store", "Gym"], must=["Stairs", "Household shelter"]),
    "black-white":  dict(W=(18, 26), H=(14, 20), bed=(3, 5), bath=(2, 4), ext=(BRICK, .35), part=[(BRICK, .2)], glass=.5, extras=["Study", "Family area"], must=["Verandah", "Stairs"]),
    "hdb-terrace":  dict(W=(7, 8.5), H=(11, 14), bed=(1, 2), bath=(1, 2), ext=(BRICK, .25), part=[(BRICK, .15)], glass=.3, extras=["Store"], must=["Stairs"], party=True),
    "loft":         dict(W=(8, 11), H=(6, 8.5), bed=(1, 1), bath=(1, 2), ext=(CONCRETE, .2), part=[(DRYWALL, .1)], glass=.6, extras=[]),
    "penthouse":  dict(W=(15, 22), H=(12, 18), bed=(3, 5), bath=(3, 5), ext=(CONCRETE, .25), part=[(DRYWALL, .1), (DRYWALL, .1), (BRICK, .15)], glass=.7, extras=["Private lift lobby", "Balcony", "Study", "Household shelter", "Utility", "Family area"]),
    "terrace":    dict(W=(6, 8), H=(14, 20), bed=(1, 3), bath=(1, 2), ext=(BRICK, .25), part=[(BRICK, .15), (BRICK, .15), (DRYWALL, .1)], glass=.3, extras=["Stairs", "Store"], party=True),
    "semi-d":     dict(W=(9, 13), H=(13, 18), bed=(1, 3), bath=(1, 3), ext=(BRICK, .25), part=[(BRICK, .15), (DRYWALL, .1)], glass=.35, extras=["Stairs", "Store", "Study"], party1=True),
    "bungalow":   dict(W=(14, 22), H=(14, 22), bed=(2, 5), bath=(2, 4), ext=(BRICK, .25), part=[(BRICK, .15), (DRYWALL, .1)], glass=.45, extras=["Stairs", "Study", "Family area", "Store", "Household shelter"]),
    "walk-up":    dict(W=(8, 11), H=(6, 9), bed=(1, 3), bath=(1, 1), ext=(BRICK, .25), part=[(BRICK, .15)], glass=.25, extras=[]),
    "shophouse":  dict(W=(5, 7), H=(18, 28), bed=(1, 3), bath=(1, 2), ext=(BRICK, .3), part=[(BRICK, .15), (DRYWALL, .1)], glass=.2, extras=["Airwell", "Stairs"], party=True),
    "studio":     dict(W=(5, 8), H=(5, 8), bed=(0, 0), bath=(1, 1), ext=(CONCRETE, .25), part=[(DRYWALL, .1), (BRICK, .15)], glass=.5, extras=[]),
    "maisonette": dict(W=(10, 14), H=(8, 11), bed=(1, 2), bath=(1, 2), ext=(CONCRETE, .25), part=[(BRICK, .15), (DRYWALL, .1)], glass=.35, extras=["Stairs", "Household shelter", "Store"]),
    "odd-shape":  dict(W=(9, 15), H=(9, 15), bed=(1, 3), bath=(1, 2), ext=(CONCRETE, .2), part=[(DRYWALL, .1), (BRICK, .15)], glass=.45, extras=["Balcony", "Study"]),
}


def generate_home(rng=None, kind=None, cells=None, fix=None, want_in=None, stairs=None, orient=True, front=True, dims=None):
    """fix: footprint from another storey (same building); want: room list; stairs: stair rect to line up with the floor below."""
    rng = np.random.default_rng() if rng is None else rng
    kind = kind or KINDS[int(rng.integers(len(KINDS)))]
    if kind == "hdb":
        m, f, meta = generate_hdb(rng); meta["px_m"] = 0.1; meta["kind"] = "hdb"; return m, f, meta
    sp = SPEC[kind]
    if fix:
        Wm, Hm, pxm = fix["Wm"], fix["Hm"], fix["pxm"]
    else:
        Wm, Hm = dims if dims else (rng.uniform(*sp["W"]), rng.uniform(*sp["H"]))
        long = cells or int(rng.integers(100, 121))
        pxm = max(Wm, Hm) / long
    P = lambda metres: max(1, int(round(metres / pxm)))          # metres -> cells
    W, H = P(Wm), P(Hm)
    if fix: x0, y0 = fix["x0"], fix["y0"]
    else: x0 = int(rng.integers(2, max(3, S - 2 - W))); y0 = int(rng.integers(2, max(3, S - 2 - H)))
    x1, y1 = min(S - 3, x0 + W), min(S - 3, y0 + H)
    m = np.zeros((S, S), np.uint8)
    foot = np.zeros((S, S), bool); foot[y0:y1 + 1, x0:x1 + 1] = True
    # odd shapes: cut a corner (L) or a notch (U)
    cut = fix["cut"] if fix else None
    if cut is None and not fix and kind in ("odd-shape", "bungalow", "condo") and rng.random() < (0.9 if kind == "odd-shape" else 0.35):
        cw, ch = int((x1 - x0) * rng.uniform(.3, .5)), int((y1 - y0) * rng.uniform(.3, .5))
        if rng.random() < 0.6:
            cx = x0 if rng.random() < .5 else x1 - cw; cy = y0 if rng.random() < .5 else y1 - ch
        else:
            cx = (x0 + x1 - cw) // 2; cy = y0 if rng.random() < .5 else y1 - ch
        cut = (cy, cx, ch, cw)
    if cut: cy, cx, ch, cw = cut; foot[cy:cy + ch + 1, cx:cx + cw + 1] = False

    # ---- rooms ----
    nbed = int(rng.integers(sp["bed"][0], sp["bed"][1] + 1)); nbath = int(rng.integers(sp["bath"][0], sp["bath"][1] + 1))
    want = ["Living and dining", "Kitchen"] + [("Master bedroom" if i == 0 else f"Bedroom {i + 1}") for i in range(nbed)]
    want += [("Master bath" if i == 0 and nbed else "Bathroom" if i < 2 else f"Bathroom {i + 1}") for i in range(nbath)]
    want += [e for e in sp["extras"] if rng.random() < 0.6] + [e for e in sp.get("must", []) if e not in want]
    if kind == "studio": want = ["Studio", "Bathroom"] + (["Kitchen"] if rng.random() < .5 else [])
    want = list(want_in) if want_in else want
    target = {"Living and dining": 3.2, "Studio": 4, "Master bedroom": 1.6, "Kitchen": 1.0, "Family area": 1.3, "Balcony": .5, "Household shelter": .35,
              "Airwell": .5, "Stairs": .5, "Store": .3, "Utility": .35, "Study": .7,
              "Private lift lobby": .4, "Guest room": 1.1, "Roof terrace": 3.5, "Shop front": 2.5,
              "Studio unit": 1.8, "Studio bath": .4, "Kitchen 2": .9, "Service yard": .3, "Verandah": 1.6, "Dry kitchen": .7, "Helper's room": .4, "Gym": .9, "Void": 1.6, "Loft bedroom": 1.6}
    weights = [target.get(n, 1.25 if n.startswith("Bedroom") else .5 if "bath" in n.lower() else .8) for n in want]

    # BSP over the footprint bounding box, splitting by area weights; leaves outside the footprint are dropped
    leaves = []
    def split(rect, items):
        ya, xa, yb, xb = rect
        if len(items) == 1:
            leaves.append((rect, items[0][0])); return
        tot = sum(w for _, w in items)
        order = items[:] if rng.random() < .5 else items[::-1]
        acc, k = 0, 1
        best = (1e9, 1)
        for k in range(1, len(order)):
            acc = sum(w for _, w in order[:k]); d = abs(acc / tot - .5)
            if d < best[0]: best = (d, k)
        k = best[1]; a = sum(w for _, w in order[:k]) / tot
        a = min(.8, max(.2, a + rng.uniform(-.05, .05)))
        if (yb - ya) * rng.uniform(.8, 1.25) > (xb - xa):
            c = int(ya + (yb - ya) * a); split((ya, xa, c, xb), order[:k]); split((c, xa, yb, xb), order[k:])
        else:
            c = int(xa + (xb - xa) * a); split((ya, xa, yb, c), order[:k]); split((ya, c, yb, xb), order[k:])
    items = list(zip(want, weights))
    # keep the big public room first in the list so it lands in a large leaf
    split((y0, x0, y1, x1), items)

    lab = np.zeros((S, S), np.int16)
    rooms = []
    for (ya, xa, yb, xb), name in leaves:
        reg = np.zeros((S, S), bool); reg[ya:yb + 1, xa:xb + 1] = True; reg &= foot
        if reg.sum() < 20: continue
        rooms.append({"name": name, "rect": (ya, xa, yb, xb), "id": len(rooms) + 1})
        lab[reg & (lab == 0)] = len(rooms)

    # balconies and terraces belong on the outside: swap with the outer room closest in size
    def outer(r): ya, xa, yb, xb = r["rect"]; return ya <= y0 + 1 or xa <= x0 + 1 or yb >= y1 - 1 or xb >= x1 - 1
    area = lambda r: (lab == r["id"]).sum()
    for r in rooms:
        if r["name"] in ("Balcony", "Roof terrace", "Verandah") and not outer(r):
            alt = [q for q in rooms if outer(q) and q["name"] not in ("Living and dining", "Stairs", "Private lift lobby", "Balcony", "Studio", "Shop front")]
            if alt:
                q = min(alt, key=lambda q: abs(area(q) - area(r))); r["name"], q["name"] = q["name"], r["name"]

    # ---- walls between rooms ----
    def mat_for(a, b):
        names = (rooms[a - 1]["name"], rooms[b - 1]["name"])
        if "Household shelter" in names or "Private lift lobby" in names: return CONCRETE, P(.3)
        if "Stairs" in names and rng.random() < .6: return CONCRETE, P(.2)
        if "Void" in names: return DRYWALL, 1                     # glass balustrade over the double-height space
        if "Balcony" in names: return BRICK, P(.1)                 # glass sliding door / window wall
        if "Airwell" in names: return BRICK, P(.15)
        mt, th = sp["part"][int(rng.integers(len(sp["part"])))]
        return mt, max(1, P(th))
    pair_mat = {}
    for y in range(S - 1):
        for x in range(S - 1):
            a = lab[y, x]
            for b in (lab[y, x + 1], lab[y + 1, x]):
                if a and b and a != b:
                    key = (min(a, b), max(a, b))
                    if key not in pair_mat: pair_mat[key] = mat_for(*key)
    edge = np.zeros((S, S), np.int32)        # draw the wall on the lower-id side boundary
    for (a, b), (mt, th) in pair_mat.items():
        A, B = lab == a, lab == b
        bd = np.zeros((S, S), bool)
        bd[:, :-1] |= A[:, :-1] & B[:, 1:]; bd[:, 1:] |= B[:, 1:] & A[:, :-1]
        bd[:-1, :] |= A[:-1, :] & B[1:, :]; bd[1:, :] |= B[1:, :] & A[:-1, :]
        ys, xs = np.nonzero(bd)
        for yy, xx in zip(ys, xs):
            m[max(0, yy - th // 2):yy - th // 2 + th, max(0, xx - th // 2):xx - th // 2 + th] = mt

    # ---- exterior shell ----
    emt, eth = sp["ext"]; t = max(2, P(eth))
    import cv2
    er = cv2.erode(np.pad(foot, 1).astype(np.uint8), np.ones((2 * t + 1, 2 * t + 1), np.uint8))[1:-1, 1:-1].astype(bool)
    shell = foot & ~er
    m[shell] = emt
    if sp.get("party") or sp.get("party1"):   # thick party walls shared with the neighbours (one side for semi-D / corner terrace)
        pt = max(t, P(.3)); both = bool(sp.get("party"))
        if (x1 - x0) < (y1 - y0):
            m[y0:y1 + 1, x0:x0 + pt] = BRICK
            if both: m[y0:y1 + 1, x1 - pt + 1:x1 + 1] = BRICK
        else:
            m[y0:y0 + pt, x0:x1 + 1] = BRICK
            if both: m[y1 - pt + 1:y1 + 1, x0:x1 + 1] = BRICK
    m[~foot] = AIR
    # structural columns at footprint corners and along the shell
    cs = max(2, P(.4))
    for yy in (y0, y1):
        for xx in np.linspace(x0, x1, int(rng.integers(2, 5))).astype(int):
            if foot[min(S - 1, max(0, yy)), min(S - 1, max(0, xx))]:
                m[max(0, yy - cs // 2):yy + cs // 2 + 1, max(0, xx - cs // 2):xx + cs // 2 + 1] = CONCRETE
    m[~foot] = AIR

    # ---- windows on exterior walls, by room ----
    labels, doors = [], []
    def room_cells(r): return lab == r["id"]
    dil = lambda M, k=1: np.pad(M, k)[:-2*k or None, :][:, :] if False else M
    for r in rooms:
        if r["name"] in ("Household shelter", "Stairs", "Store"): continue
        R = room_cells(r)
        near = np.zeros_like(R)
        near[1:] |= R[:-1]; near[:-1] |= R[1:]; near[:, 1:] |= R[:, :-1]; near[:, :-1] |= R[:, 1:]
        for _ in range(t): 
            n2 = near.copy(); n2[1:] |= near[:-1]; n2[:-1] |= near[1:]; n2[:, 1:] |= near[:, :-1]; n2[:, :-1] |= near[:, 1:]; near = n2
        ext_here = shell & near
        if sp.get("party") and kind != "terrace" and False: pass
        ys, xs = np.nonzero(ext_here & (m == emt))
        if not len(ys): continue
        frac = sp["glass"] * (1.6 if r["name"] in ("Living and dining", "Balcony", "Studio") else .6 if "bath" in r["name"].lower() else 1)
        # glass on a fraction of each straight run (rows and columns separately)
        for axis in (0, 1):
            coords = sorted(set(ys if axis == 0 else xs))
            for c in coords:
                sel = (ys == c) if axis == 0 else (xs == c)
                run = np.sort((xs if axis == 0 else ys)[sel])
                if len(run) < P(1.2): continue
                L = len(run); w = int(L * min(.9, frac * rng.uniform(.6, 1.2)))
                if w < P(.6): continue
                s0 = run[0] + int(rng.integers(0, max(1, L - w)))
                for v in range(s0, s0 + w):
                    yy, xx = (c, v) if axis == 0 else (v, c)
                    if m[yy, xx] == emt and shell[yy, xx]: m[yy, xx] = BRICK if emt != BRICK else BRICK
        if r["name"] == "Verandah":    # colonial verandah: open sides between masonry columns
            ys2, xs2 = np.nonzero(ext_here)
            for yy, xx in zip(ys2, xs2): m[yy, xx] = CONCRETE if ((yy + xx) // max(2, P(.4))) % max(3, P(3)) == 0 else AIR
        if r["name"] == "Balcony":     # balcony: open-air outer side with a low parapet only
            m[ext_here & ~np.isin(m, [CONCRETE])] = BRICK

    # ---- doors: spanning tree from the living area over shared walls ----
    adj = {}
    for (a, b) in pair_mat: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    root = next((r["id"] for r in rooms if r["name"] in ("Living and dining", "Studio")), rooms[0]["id"])
    public = {"Living and dining", "Family area", "Studio", "Kitchen"}
    seen, frontier = {root}, [root]
    def cut_door(a, b, width_m, closed=None, leaf=DRYWALL):
        A, B = lab == a, lab == b
        bd = np.zeros((S, S), bool)
        bd[:, :-1] |= A[:, :-1] & B[:, 1:]; bd[:-1, :] |= A[:-1, :] & B[1:, :]
        bd[:, :-1] |= B[:, :-1] & A[:, 1:]; bd[:-1, :] |= B[:-1, :] & A[1:, :]
        ys, xs = np.nonzero(bd)
        if len(ys) < 3: return False
        horiz = len(set(ys)) < len(set(xs))         # wall runs along x
        line = ys if horiz else xs
        c = int(np.bincount(line).argmax()); sel = line == c
        run = np.sort((xs if horiz else ys)[sel]); w = P(width_m)
        if len(run) < w + 2: w = max(2, len(run) - 2)
        if len(run) < 3: return False
        p = int(run[0] + 1 + rng.integers(0, max(1, len(run) - w - 1)))
        mt, th = pair_mat[(min(a, b), max(a, b))]; th += 2
        if horiz: m[c - th // 2 - 1:c + th // 2 + 2, p:p + w] = AIR
        else: m[p:p + w, c - th // 2 - 1:c + th // 2 + 2] = AIR
        closed = rng.random() < .4 if closed is None else closed
        if closed:
            if horiz: m[c, p:p + w] = leaf
            else: m[p:p + w, c] = leaf
        into = 1 if (B[min(S - 1, c + 2), p + w // 2] if horiz else B[p + w // 2, min(S - 1, c + 2)]) else -1
        hinge = (p, c) if horiz else (c, p); tip = (p + w, c) if horiz else (c, p + w)
        opn = (p, c + into * w) if horiz else (c + into * w, p)
        doors.append({"hinge": hinge, "tip": tip, "open": opn})
        return True
    order = []
    while frontier:
        a = frontier.pop(0)
        nb = sorted(adj.get(a, []), key=lambda b: rooms[b - 1]["name"] not in public)
        for b in nb:
            if b in seen: continue
            nm = rooms[b - 1]["name"]
            if rooms[a - 1]["name"].lower().endswith("bath") or "bath" in rooms[a - 1]["name"].lower(): continue
            if nm == "Household shelter":
                ok = cut_door(a, b, .8, closed=True, leaf=CONCRETE)
            elif nm in ("Balcony",):
                ok = cut_door(a, b, 1.8, closed=False)
            elif nm == "Airwell":
                ok = cut_door(a, b, 1.5, closed=False)
            elif "bath" in nm.lower():
                ok = cut_door(a, b, .7)
            elif nm in public and rooms[a - 1]["name"] in public:
                ok = cut_door(a, b, rng.uniform(1.2, 2.2), closed=False)
            else:
                ok = cut_door(a, b, rng.uniform(.8, .9))
            if ok: seen.add(b); frontier.append(b)
    # rooms not reached through a door (e.g. only touching baths) get a door to any neighbour
    for r in rooms:
        if r["id"] not in seen:
            for b in adj.get(r["id"], []):
                if b in seen and cut_door(b, r["id"], .8): seen.add(r["id"]); break

    # ---- upper storey: stair core lined up with the floor below ----
    if stairs is not None:
        ya, xa, yb, xb = stairs; th = max(1, P(.15))
        box = np.zeros((S, S), bool); box[ya:yb + 1, xa:xb + 1] = True; box &= foot
        m[box & ~shell] = AIR
        ring = box & ~shell
        inner = np.zeros((S, S), bool); inner[ya + th:yb + 1 - th, xa + th:xb + 1 - th] = True
        m[ring & ~inner] = BRICK
        # opening on the side that faces the middle of the home
        cy0, cx0 = (y0 + y1) / 2, (x0 + x1) / 2
        sides = [("t", abs(ya - cy0) + (0 if ya > y0 + t else 99)), ("b", abs(yb - cy0) + (0 if yb < y1 - t else 99)),
                 ("l", abs(xa - cx0) + (0 if xa > x0 + t else 99)), ("r", abs(xb - cx0) + (0 if xb < x1 - t else 99))]
        side = min(sides, key=lambda q: q[1])[0]; w = P(1.0)
        if side in "tb":
            rr = ya if side == "t" else yb; p = (xa + xb - w) // 2
            m[rr - th:rr + th + 1, p:p + w] = AIR
        else:
            cc = xa if side == "l" else xb; p = (ya + yb - w) // 2
            m[p:p + w, cc - th:cc + th + 1] = AIR
        lab[box] = 0
        rooms.append({"name": "Stairs", "rect": (ya, xa, yb, xb), "id": len(rooms) + 1}); lab[box] = len(rooms)
    stair_rect = next((r["rect"] for r in rooms if r["name"] == "Stairs"), None)

    # ---- main entrance on the exterior of the living area / kitchen ----
    entrance = None
    cand = [r for r in rooms if r["name"] == "Private lift lobby"] + [r for r in rooms if r["name"] in ("Living and dining", "Studio", "Family area", "Shop front")] + [r for r in rooms if r["name"] == "Kitchen"]
    for r in (cand if front else []):
        R = room_cells(r); ys, xs = np.nonzero(R)
        sides = []
        for (yy, xx, dy, dx) in ((ys.min(), None, 1, 0), (ys.max(), None, -1, 0), (None, xs.min(), 0, 1), (None, xs.max(), 0, -1)):
            if yy is not None:
                row = xs[ys == yy]; wy = yy + dy * (t // 2)
                if 0 <= wy < S and len(row) > P(1.6) and shell[wy, row].sum() > P(1.2): sides.append(("h", wy, row.min(), row.max(), dy))
            else:
                col = ys[xs == xx]; wx = xx + dx * (t // 2)
                if 0 <= wx < S and len(col) > P(1.6) and shell[col, wx].sum() > P(1.2): sides.append(("v", wx, col.min(), col.max(), dx))
        if not sides: continue
        o, c, a, b, into = sides[int(rng.integers(len(sides)))]
        w = P(rng.uniform(.9, 1.05)); p = int(rng.integers(a + 1, max(a + 2, b - w - 1)))
        if o == "h": m[c - t:c + t + 1, p:p + w] = AIR; m[c, p:p + w] = BRICK if kind != "condo" else DRYWALL
        else: m[p:p + w, c - t:c + t + 1] = AIR; m[p:p + w, c] = BRICK if kind != "condo" else DRYWALL
        m[~foot] = AIR
        if o == "h":
            entrance = {"x": p + w / 2, "y": float(c), "dx": 0, "dy": into}
            doors.append({"hinge": (p, c), "tip": (p + w, c), "open": (p, c + into * w)})
        else:
            entrance = {"x": float(c), "y": p + w / 2, "dx": into, "dy": 0}
            doors.append({"hinge": (c, p), "tip": (c, p + w), "open": (c + into * w, p)})
        break
    if entrance is None: entrance = {"x": float(x0), "y": float((y0 + y1) / 2), "dx": 1, "dy": 0, "none": True}

    # stairs: draw treads (thin drywall lines) so they read like a stair core
    for r in rooms:
        if r["name"] == "Stairs":
            ya, xa, yb, xb = r["rect"]
            step = max(2, P(.28))
            if (yb - ya) > (xb - xa):
                for yy in range(ya + 3, yb - 2, step): m[yy, xa + 2:xb - 1] = np.where(m[yy, xa + 2:xb - 1] == 0, DRYWALL, m[yy, xa + 2:xb - 1])
            else:
                for xx in range(xa + 3, xb - 2, step): m[ya + 2:yb - 1, xx] = np.where(m[ya + 2:yb - 1, xx] == 0, DRYWALL, m[ya + 2:yb - 1, xx])
    m[~foot] = AIR
    for r in rooms:
        ys, xs = np.nonzero(room_cells(r))
        if len(xs) < 20: continue
        labels.append({"name": r["name"], "x": float(xs.mean()), "y": float(ys.mean())})
    meta = {"entrance": entrance, "doors": doors, "labels": labels, "kind": kind}
    if not orient:
        meta.update(px_m=round(pxm, 4), _fix={"Wm": Wm, "Hm": Hm, "pxm": pxm, "x0": x0, "y0": y0, "cut": cut}, _stairs=stair_rect)
        return m, foot, meta
    T, FX, FY = rng.random() < .5, rng.random() < .5, rng.random() < .5
    m, foot, meta = _orient(m, foot, meta, T, FX, FY, S)
    meta["px_m"] = round(pxm, 4); meta["kind"] = kind
    return m, foot, meta


STOREYS = {   # kind: list of room lists, ground floor first
    "terrace": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Store"],
                ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom"],
                ["Bedroom 4", "Study", "Bathroom", "Family area"]],
    "semi-d": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Guest room", "Store"],
               ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom", "Family area"],
               ["Bedroom 4", "Study", "Bathroom", "Family area"]],
    "bungalow": [["Living and dining", "Kitchen", "Family area", "Guest room", "Bathroom", "Stairs", "Household shelter", "Store"],
                 ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bedroom 4", "Bathroom", "Family area", "Study"],
                 ["Bedroom 5", "Study", "Bathroom", "Family area"]],
    "shophouse": [["Shop front", "Kitchen", "Bathroom", "Stairs", "Airwell"],
                  ["Living and dining", "Master bedroom", "Master bath", "Bathroom"],
                  ["Bedroom 2", "Bedroom 3", "Bathroom"]],
    "corner-terrace": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Guest room", "Store"],
                       ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom"],
                       ["Bedroom 4", "Study", "Bathroom", "Family area"]],
    "cluster": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Store"],
                ["Master bedroom", "Master bath", "Bedroom 2", "Bathroom"],
                ["Bedroom 3", "Family area", "Bathroom"]],
    "gcb": [["Living and dining", "Dry kitchen", "Kitchen", "Family area", "Guest room", "Bathroom", "Stairs", "Household shelter", "Helper's room", "Store", "Gym"],
            ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bedroom 4", "Bedroom 5", "Bathroom", "Bathroom 3", "Bathroom 4", "Study", "Family area"]],
    "black-white": [["Verandah", "Living and dining", "Kitchen", "Study", "Bathroom", "Stairs", "Store"],
                    ["Verandah", "Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom", "Family area"]],
    "hdb-terrace": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Store"],
                    ["Master bedroom", "Master bath", "Bedroom 2", "Bathroom"]],
    "loft": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Balcony", "Utility"],
             ["Loft bedroom", "Master bath", "Void"]],
    "penthouse": [["Private lift lobby", "Living and dining", "Kitchen", "Household shelter", "Guest room", "Bathroom", "Stairs", "Balcony", "Utility"],
                  ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom", "Family area", "Study"],
                  ["Roof terrace", "Family area", "Bathroom"]],
    "maisonette": [["Living and dining", "Kitchen", "Bathroom", "Stairs", "Household shelter"],
                   ["Master bedroom", "Master bath", "Bedroom 2", "Bedroom 3", "Bathroom"]],
}


def generate_storeys(rng=None, kind="terrace", levels=2):
    """Several storeys of one building: same footprint, stairs lined up. Returns [(m, foot, meta), ...] ground floor first."""
    rng = np.random.default_rng() if rng is None else rng
    plans = STOREYS[kind][:levels]
    out = [generate_home(rng, kind, want_in=plans[0], orient=False)]
    fix, st = out[0][2]["_fix"], out[0][2]["_stairs"]
    for w in plans[1:]:
        out.append(generate_home(rng, kind, fix=fix, want_in=[n for n in w if n != "Stairs"], stairs=st, orient=False, front=False))
    T, FX, FY = rng.random() < .5, rng.random() < .5, rng.random() < .5
    res = []
    for k, (m, f, meta) in enumerate(out):
        pxm = meta["px_m"]
        m, f, meta = _orient(m, f, {kk: meta[kk] for kk in ("entrance", "doors", "labels", "kind")}, T, FX, FY, S)
        meta["px_m"] = pxm
        if k: meta["entrance"] = None
        res.append((m, f, meta))
    return res
