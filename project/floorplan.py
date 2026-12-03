"""Procedural HDB / apartment floor plan generator.

Each map is a 128x128 uint8 grid of material codes:
    0 = open air, 1 = drywall / wooden door, 2 = brick / glass window,
    3 = reinforced concrete (structural walls, columns, household bomb shelter).
Scale: 1 pixel = 0.1 m, so a map covers 12.8 m x 12.8 m (a 4-room HDB is ~90 m^2).
"""
import numpy as np
import cv2

AIR, DRYWALL, BRICK, CONCRETE = 0, 1, 2, 3
SIZE = 128


def _bsp(rng, rect, rooms, walls, min_room=20, depth=0):
    """Recursively split rect=(y0,x0,y1,x1) into rooms; record the dividing walls."""
    y0, x0, y1, x1 = rect
    h, w = y1 - y0, x1 - x0
    can_h, can_v = h >= 2 * min_room, w >= 2 * min_room
    if (not can_h and not can_v) or (depth >= 2 and rng.random() < 0.25):
        rooms.append(rect)
        return
    split_rows = can_h and (not can_v or (h > w if abs(h - w) > 8 else rng.random() < 0.5))
    if split_rows:
        s = int(rng.integers(y0 + min_room, y1 - min_room + 1))
        walls.append(("h", s, x0, x1))
        _bsp(rng, (y0, x0, s, x1), rooms, walls, min_room, depth + 1)
        _bsp(rng, (s, x0, y1, x1), rooms, walls, min_room, depth + 1)
    else:
        s = int(rng.integers(x0 + min_room, x1 - min_room + 1))
        walls.append(("v", s, y0, y1))
        _bsp(rng, (y0, x0, y1, s), rooms, walls, min_room, depth + 1)
        _bsp(rng, (y0, s, y1, x1), rooms, walls, min_room, depth + 1)


def _draw_wall(m, orient, c, a, b, thick, mat):
    lo = c - thick // 2
    if orient == "h":
        m[lo:lo + thick, a:b + 1] = mat
    else:
        m[a:b + 1, lo:lo + thick] = mat


def _carve_door(rng, m, orient, c, a, b, thick):
    length = b - a
    door = int(rng.integers(8, 11))                       # 0.8-1.0 m door
    if length < door + 6:
        return
    p = int(rng.integers(a + 3, b - door - 2))
    mat = AIR if rng.random() < 0.5 else DRYWALL          # open door vs closed wooden door
    lo = c - thick // 2 - 1
    if orient == "h":
        m[lo:lo + thick + 2, p:p + door] = mat
    else:
        m[p:p + door, lo:lo + thick + 2] = mat


def generate_floorplan(rng=None, size=SIZE, style="classic"):
    """Returns (material_map uint8 [size,size], footprint bool mask).
    style="dense" mimics real condo/BTO drawings read from images: the flat fills the map,
    more and smaller rooms, more and thicker concrete walls, and joinery blocks (wardrobes,
    kitchen counters) along walls."""
    rng = np.random.default_rng() if rng is None else rng
    dense = style == "dense"
    m = np.zeros((size, size), np.uint8)

    # 1. Apartment footprint: a rectangle, sometimes with a corner cut out (L-shape).
    t, b_, l, r = rng.integers(3, 9, size=4) if dense else rng.integers(3, 16, size=4)
    y0, y1, x0, x1 = int(t), size - 1 - int(b_), int(l), size - 1 - int(r)
    foot = np.zeros((size, size), bool)
    foot[y0:y1 + 1, x0:x1 + 1] = True
    if rng.random() < 0.4:
        ch, cw = int(rng.integers(20, (y1 - y0) // 2)), int(rng.integers(20, (x1 - x0) // 2))
        cy = y0 if rng.random() < 0.5 else y1 - ch + 1
        cx = x0 if rng.random() < 0.5 else x1 - cw + 1
        foot[cy:cy + ch, cx:cx + cw] = False

    # 2. Interior walls from binary space partitioning.
    rooms, walls = [], []
    _bsp(rng, (y0, x0, y1, x1), rooms, walls, min_room=int(rng.integers(13, 19) if dense else rng.integers(18, 26)))
    interior = np.zeros_like(m)
    specs = []
    for (o, c, a, b) in walls:
        u = rng.random()
        if dense:
            mat, thick = (DRYWALL, 1) if u < 0.2 else (BRICK, int(rng.integers(1, 3))) if u < 0.5 else (CONCRETE, int(rng.integers(1, 4)))
        else:
            mat, thick = (DRYWALL, 1) if u < 0.55 else (BRICK, 2) if u < 0.85 else (CONCRETE, int(rng.integers(2, 4)))
        _draw_wall(interior, o, c, a, b, thick, mat)
        specs.append((o, c, a, b, thick))
    for (o, c, a, b, thick) in specs:                     # doors after all walls are drawn
        _carve_door(rng, interior, o, c, a, b, thick)

    # 3. Concrete columns at some room corners (structural frame).
    for (ry0, rx0, ry1, rx1) in rooms:
        for (cy, cx) in [(ry0, rx0), (ry0, rx1), (ry1, rx0), (ry1, rx1)]:
            if rng.random() < 0.25:
                k = int(rng.integers(3, 6))
                interior[max(cy - k // 2, 0):cy + k // 2 + 1, max(cx - k // 2, 0):cx + k // 2 + 1] = CONCRETE
    if dense:   # joinery: wardrobes / counters hugging room walls, read as solid blocks
        for (ry0, rx0, ry1, rx1) in rooms:
            if rng.random() < 0.6:
                d, L = int(rng.integers(4, 8)), int(rng.integers(8, 22))
                if rng.random() < 0.5:
                    yy = ry0 + 1 if rng.random() < 0.5 else ry1 - d
                    xx = int(rng.integers(rx0 + 1, max(rx0 + 2, rx1 - L)))
                    interior[yy:yy + d, xx:xx + L] = DRYWALL
                else:
                    xx = rx0 + 1 if rng.random() < 0.5 else rx1 - d
                    yy = int(rng.integers(ry0 + 1, max(ry0 + 2, ry1 - L)))
                    interior[yy:yy + L, xx:xx + d] = DRYWALL
    m[foot] = interior[foot]

    # 4. Household bomb shelter: a ~1.5 x 2.2 m concrete box (250-300 mm walls, steel door
    #    treated as concrete) in the corner of one room.
    big = [rm for rm in rooms if (rm[2] - rm[0]) > 22 and (rm[3] - rm[1]) > 22]
    if big:
        ry0, rx0, ry1, rx1 = big[int(rng.integers(len(big)))]
        sh, sw = (int(rng.integers(15, 20)), int(rng.integers(20, 25)))
        if rng.random() < 0.5:
            sh, sw = sw, sh
        sh, sw = min(sh, ry1 - ry0), min(sw, rx1 - rx0)
        sy = ry0 if rng.random() < 0.5 else ry1 - sh
        sx = rx0 if rng.random() < 0.5 else rx1 - sw
        th = int(rng.integers(3, 4))
        box = np.zeros_like(foot)
        box[sy:sy + sh + 1, sx:sx + sw + 1] = True
        inner = np.zeros_like(foot)
        inner[sy + th:sy + sh + 1 - th, sx + th:sx + sw + 1 - th] = True
        m[box & foot] = CONCRETE
        m[inner & foot] = AIR

    # 5. Exterior wall (concrete or brick) along the footprint edge, with glass windows.
    ext_t = int(rng.integers(2, 4))
    k = np.ones((2 * ext_t + 1, 2 * ext_t + 1), np.uint8)
    edge = foot & ~cv2.erode(foot.astype(np.uint8), k, borderValue=0).astype(bool)
    ext_mat = CONCRETE if rng.random() < (0.85 if dense else 0.6) else BRICK
    m[edge] = ext_mat
    # windows: random stretches of the edge become glass
    ys, xs = np.nonzero(edge)
    for _ in range(int(rng.integers(3, 8))):
        i = int(rng.integers(len(ys)))
        L = int(rng.integers(8, 20))
        win = np.zeros_like(edge)
        win[max(ys[i] - L // 2, 0):ys[i] + L // 2, max(xs[i] - L // 2, 0):xs[i] + L // 2] = True
        win &= edge
        # keep windows on straight stretches only (skip corners)
        m[win] = BRICK  # glass ~ brick class (-6 dB)
    # main entrance door (wood) on the edge
    i = int(rng.integers(len(ys)))
    ent = np.zeros_like(edge)
    ent[max(ys[i] - 5, 0):ys[i] + 5, max(xs[i] - 5, 0):xs[i] + 5] = True
    m[ent & edge] = DRYWALL
    return m, foot


def random_router(rng, material, foot):
    """Random open-air pixel inside the apartment. Returns (x, y)."""
    ys, xs = np.nonzero(foot & (material == AIR))
    i = int(rng.integers(len(ys)))
    return int(xs[i]), int(ys[i])


# ---------------------------------------------------------------------------
# Realistic HDB layouts (style="hdb")
# ---------------------------------------------------------------------------
def generate_hdb(rng=None, size=SIZE, rooms=None):
    """A realistic HDB flat (3-, 4- or 5-room) in the layout HDB actually uses:
    main entrance from the common corridor into a foyer, kitchen + service yard and the
    household shelter along the corridor side, living/dining on the window side, a short
    corridor to the bedrooms, a common bathroom, and a master bedroom with its own bath.

    Returns (material uint8 [size,size], footprint bool, meta) where meta holds
    "entrance": {"x","y","dx","dy"} (door centre and inward direction),
    "doors": [{"hinge":(x,y),"tip":(x,y),"open":(x,y)}] for drawing door swings,
    "labels": [{"name","x","y"}] room names at room centres."""
    rng = np.random.default_rng() if rng is None else rng
    U = lambda a, b: int(rng.integers(a, b + 1))
    kind = rooms or int(rng.choice([3, 4, 4, 5]))
    W = {3: U(92, 104), 4: U(104, 116), 5: U(114, 122)}[kind]
    H = {3: U(70, 80), 4: U(78, 90), 5: U(84, 96)}[kind]
    x0 = U(2, size - 3 - W); y0 = U(2, size - 3 - H)
    x1, y1 = x0 + W, y0 + H
    m = np.zeros((size, size), np.uint8)
    doors, labels, walls = [], [], []

    def R(ya, yb, xa, xb, v):
        m[max(ya, 0):min(yb, size - 1) + 1, max(xa, 0):min(xb, size - 1) + 1] = v

    def wall_h(y, xa, xb, mat, t):      # horizontal wall centred on row y
        R(y - t // 2, y - t // 2 + t - 1, xa, xb, mat); walls.append(("h", y, xa, xb, t))

    def wall_v(x, ya, yb, mat, t):
        R(ya, yb, x - t // 2, x - t // 2 + t - 1, mat); walls.append(("v", x, ya, yb, t))

    def door(orient, c, a, b, t, width, into, closed=None, leaf=DRYWALL, at=None):
        """Cut a door of `width` in the wall (orient, c) between a..b; it swings towards
        `into` (+1 = increasing y/x). Returns the door centre."""
        p = at if at is not None else U(a + 3, max(a + 3, b - width - 3))
        lo = c - t // 2 - 1
        closed = rng.random() < 0.5 if closed is None else closed
        fill = leaf if closed else AIR
        if orient == "h":
            R(lo, lo + t + 1, p, p + width - 1, AIR)
            if closed: R(c, c, p, p + width - 1, fill)
            hinge, tip = (p, c), (p + width, c)
            opn = (p, c + into * width)
        else:
            R(p, p + width - 1, lo, lo + t + 1, AIR)
            if closed: R(p, p + width - 1, c, c, fill)
            hinge, tip = (c, p), (c, p + width)
            opn = (c + into * width, p)
        doors.append({"hinge": hinge, "tip": tip, "open": opn})
        return p + width / 2

    t_ext = U(2, 3)
    ext = CONCRETE if rng.random() < 0.85 else BRICK
    part = lambda: (DRYWALL, 1) if rng.random() < 0.5 else (BRICK, 2)

    # --- zones -------------------------------------------------------------
    xp = x0 + int(W * rng.uniform(0.47, 0.56))          # public | private split
    dk = U(26, 31)                                       # depth of the corridor-side strip
    yk = y0 + dk
    # corridor-side strip, from x0: [service yard] kitchen | shelter | foyer
    yard = U(12, 15) if kind >= 4 else 0
    sw = U(15, 17)                                       # shelter ~1.6 m wide
    foyer = U(13, 17)
    kw = (xp - x0) - yard - sw - foyer
    if kw < 20:
        yard = 0; kw = (xp - x0) - sw - foyer
    xk0 = x0 + yard; xs0 = xk0 + kw; xf0 = xs0 + sw

    # private zone: top rooms | corridor | bottom rooms
    cw = U(11, 13)
    yc0 = y0 + U(30, 36); yc1 = yc0 + cw
    if yc1 > y1 - 30: yc1 = y1 - 30; yc0 = yc1 - cw

    # --- walls ----------------------------------------------------------------
    # kitchen / yard / shelter / foyer strip
    kmat, kt = BRICK, 2
    wall_h(yk, x0, xs0, kmat, kt)                        # kitchen (and yard) to living
    if yard:
        wall_v(xk0, y0, yk, BRICK, 2)
    # shelter: closed concrete box with a steel door into the foyer side
    sd = U(19, min(23, dk - 1))
    R(y0, y0 + sd, xs0, xs0 + sw, CONCRETE)
    R(y0 + 3, y0 + sd - 3, xs0 + 3, xs0 + sw - 3, AIR)
    # private zone dividing wall (often a concrete shear wall) with the corridor opening
    pm = CONCRETE if rng.random() < 0.5 else BRICK
    wall_v(xp, y0, yc0 - 1, pm, U(2, 3))
    wall_v(xp, yc1 + 1, y1, pm, U(2, 3))
    wall_h(yc0, xp, x1, *part()[::-1][::-1])
    wall_h(yc1, xp, x1, *part()[::-1][::-1])

    # top rooms: common bath + bedroom(s)
    bw = U(15, 19)
    top = [("Bathroom", bw)]
    rest = x1 - xp - bw
    if kind == 5 and rest >= 58:
        a = rest // 2 + U(-4, 4); top += [("Bedroom 2", a), ("Bedroom 3", rest - a)]
    else:
        top += [("Bedroom 2", rest)]
    if rng.random() < 0.5: top = top[::-1]
    xa = xp; top_rooms = []
    for name, w_ in top:
        top_rooms.append((name, xa, xa + w_)); xa += w_
    for (_, a, _b) in top_rooms[1:]:
        mt, tt = (BRICK, 2)
        wall_v(a, y0, yc0, mt, tt)

    # bottom rooms: master bedroom (+ attached bath), maybe bedroom 3 for 4/5-room
    bot = []
    restb = x1 - xp
    if kind >= 4 and restb >= 62 and not any(n == "Bedroom 3" for n, *_ in top_rooms):
        a = U(28, 32); bot = [("Bedroom 3", xp, xp + a), ("Master bedroom", xp + a, x1)]
    else:
        bot = [("Master bedroom", xp, x1)]
    if rng.random() < 0.5 and len(bot) == 2:
        a = x1 - (bot[0][2] - bot[0][1]); bot = [("Master bedroom", xp, a), ("Bedroom 3", a, x1)]
    for (_, a, _b) in bot[1:]:
        wall_v(a, yc1, y1, *part())
    # attached bath in the master bedroom, against the corridor, at its far end
    mname, ma, mb = [b for b in bot if b[0] == "Master bedroom"][0]
    mbw, mbd = U(15, 18), U(17, 21)
    far_right = mb == x1 or rng.random() < 0.5
    bx0, bx1 = (mb - mbw, mb) if far_right else (ma, ma + mbw)
    wall_h(yc1 + mbd, bx0, bx1, BRICK, 2)
    wall_v(bx0 if far_right else bx1, yc1, yc1 + mbd, BRICK, 2)

    # --- exterior shell ----------------------------------------------------------
    foot = np.zeros((size, size), bool); foot[y0:y1 + 1, x0:x1 + 1] = True
    R(y0, y0 + t_ext - 1, x0, x1, ext); R(y1 - t_ext + 1, y1, x0, x1, ext)
    R(y0, y1, x0, x0 + t_ext - 1, ext); R(y0, y1, x1 - t_ext + 1, x1, ext)
    for (cy, cx) in [(y0, x0), (y0, x1), (y1, x0), (y1, x1), (y0, xp), (y1, xp)]:
        k = U(4, 6); R(cy - k // 2, cy + k // 2, cx - k // 2, cx + k // 2, CONCRETE)
    m[~foot] = AIR

    def window(orient, c, a, b):
        L = b - a
        if L < 6: return
        if orient == "h": R(c - t_ext + 1 if c == y1 else c, c if c == y1 else c + t_ext - 1, a, b, BRICK)
        else: R(a, b, c - t_ext + 1 if c == x1 else c, c if c == x1 else c + t_ext - 1, BRICK)

    # living / dining: long window or balcony glazing on the facade
    la, lb = x0 + 6, xp - 6
    s = U(0, (lb - la) // 4); window("h", y1, la + s, lb - U(0, (lb - la) // 4))
    if rng.random() < 0.5: window("v", x0, yk + 8, y1 - 8)
    # kitchen + yard windows on the corridor side
    window("h", y0, xk0 + 5, xs0 - 5)
    if yard: window("v", x0, y0 + 4, yk - 4)
    for name, a, b in top_rooms:
        if name == "Bathroom": window("h", y0, a + 4, a + 10)
        else: window("h", y0, a + 6, b - 6)
    for name, a, b in bot:
        lo, hi = (a + 6, b - 6)
        if name == "Master bedroom": lo, hi = (a + 6, bx0 - 4) if far_right else (bx1 + 4, b - 6)
        window("h", y1, lo, hi)
    if rng.random() < 0.6: window("v", x1, y0 + 6, yc0 - 6)
    if rng.random() < 0.6: window("v", x1, yc1 + 6, y1 - 6)

    # --- doors (cut last so they go through everything) ---------------------------
    # main entrance: timber door + gate into the foyer from the common corridor
    ex = U(xf0 + 2, max(xf0 + 2, xp - 12))
    door("h", y0 + t_ext // 2, xf0, xp, t_ext + 1, 9, +1, closed=True, leaf=BRICK, at=ex)
    entrance = {"x": ex + 4.5, "y": y0 + 0.5, "dx": 0, "dy": 1}
    # shelter steel door faces the foyer
    door("v", xs0 + sw - 1, y0 + 4, y0 + sd - 4, 4, 8, +1, closed=True, leaf=CONCRETE)
    # kitchen opening to living / dining
    door("h", yk, xk0, xs0, kt, U(9, 12), +1, closed=False)
    if yard: door("v", xk0, y0, yk, 2, 8, +1)
    # private rooms open off the corridor
    for name, a, b in top_rooms:
        door("h", yc0, a + 1, b - 1, 2, 7 if name == "Bathroom" else 9, -1)
    for name, a, b in bot:
        if name == "Master bedroom":
            lo, hi = (a + 1, bx0 - 1) if far_right else (bx1 + 1, b - 1)
            door("h", yc1, lo, hi, 2, 9, +1)
            door("v", bx0 if far_right else bx1, yc1 + 2, yc1 + mbd - 2, 2, 7, -1 if far_right else +1)
        else:
            door("h", yc1, a + 1, b - 1, 2, 9, +1)

    # --- labels ------------------------------------------------------------------
    lab = lambda n, xa_, xb_, ya_, yb_: labels.append({"name": n, "x": (xa_ + xb_) / 2, "y": (ya_ + yb_) / 2})
    lab("Living and dining", x0, xp, yk, y1)
    lab("Kitchen", xk0, xs0, y0, yk)
    if yard: lab("Service yard", x0, xk0, y0, yk)
    lab("Household shelter", xs0, xs0 + sw, y0, y0 + sd)
    lab("Corridor", xp, x1, yc0, yc1)
    for name, a, b in top_rooms: lab(name, a, b, y0, yc0)
    for name, a, b in bot:
        if name == "Master bedroom":
            lab(name, *((a, bx0) if far_right else (bx1, b)), yc1, y1)
        else:
            lab(name, a, b, yc1, y1)
    lab("Master bath", bx0, bx1, yc1, yc1 + mbd)

    meta = {"entrance": entrance, "doors": doors, "labels": labels, "kind": kind}
    # --- random orientation (8 symmetries) ---------------------------------------
    T, FX, FY = rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.5
    m, foot, meta = _orient(m, foot, meta, T, FX, FY, size)
    return m, foot, meta


def _orient(m, foot, meta, T, FX, FY, size):
    def pt(x, y):
        if T: x, y = y, x
        if FX: x = size - 1 - x
        if FY: y = size - 1 - y
        return x, y
    if T: m, foot = m.T.copy(), foot.T.copy()
    if FX: m, foot = m[:, ::-1].copy(), foot[:, ::-1].copy()
    if FY: m, foot = m[::-1].copy(), foot[::-1].copy()
    e = meta["entrance"]
    ex, ey = pt(e["x"], e["y"]); qx, qy = pt(e["x"] + e["dx"], e["y"] + e["dy"])
    out = {"kind": meta["kind"], "entrance": {"x": ex, "y": ey, "dx": qx - ex, "dy": qy - ey},
           "doors": [{k: pt(*d[k]) for k in ("hinge", "tip", "open")} for d in meta["doors"]],
           "labels": [dict(l, **dict(zip(("x", "y"), pt(l["x"], l["y"])))) for l in meta["labels"]]}
    return m, foot, out
