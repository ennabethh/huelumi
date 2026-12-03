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
