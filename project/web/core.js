// ---------- seeded RNG ----------
let seed = 1;
const rand = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const ri = (a, b) => a + Math.floor(rand() * (b - a));   // integer in [a, b)

// ---------- procedural HDB flat ----------
function genPlan() {
  const m = new Uint8Array(S * S), foot = new Uint8Array(S * S), inter = new Uint8Array(S * S);
  const rect = (arr, ya, yb, xa, xb, v, mask) => { for (let y = Math.max(ya, 0); y <= Math.min(yb, S - 1); y++) for (let x = Math.max(xa, 0); x <= Math.min(xb, S - 1); x++) if (!mask || mask[y * S + x]) arr[y * S + x] = v; };
  const y0 = ri(3, 16), y1 = S - 1 - ri(3, 16), x0 = ri(3, 16), x1 = S - 1 - ri(3, 16);
  rect(foot, y0, y1, x0, x1, 1);
  if (rand() < .4) {
    const ch = ri(20, (y1 - y0) >> 1), cw = ri(20, (x1 - x0) >> 1);
    const cy = rand() < .5 ? y0 : y1 - ch + 1, cx = rand() < .5 ? x0 : x1 - cw + 1;
    rect(foot, cy, cy + ch - 1, cx, cx + cw - 1, 0);
  }
  const rooms = [], walls = [], minR = ri(18, 26);
  (function bsp(r, d) {
    const [a, b, c, e] = r, h = c - a, w = e - b, cH = h >= 2 * minR, cV = w >= 2 * minR;
    if ((!cH && !cV) || (d >= 2 && rand() < .25)) { rooms.push(r); return; }
    const rows = cH && (!cV || (Math.abs(h - w) > 8 ? h > w : rand() < .5));
    if (rows) { const s = ri(a + minR, c - minR + 1); walls.push(["h", s, b, e]); bsp([a, b, s, e], d + 1); bsp([s, b, c, e], d + 1); }
    else { const s = ri(b + minR, e - minR + 1); walls.push(["v", s, a, c]); bsp([a, b, c, s], d + 1); bsp([a, s, c, e], d + 1); }
  })([y0, x0, y1, x1], 0);
  const specs = walls.map(([o, c, a, b]) => {
    const u = rand(); const [mat, th] = u < .55 ? [1, 1] : u < .85 ? [2, 2] : [3, ri(2, 4)];
    const lo = c - (th >> 1);
    if (o === "h") rect(inter, lo, lo + th - 1, a, b, mat); else rect(inter, a, b, lo, lo + th - 1, mat);
    return [o, c, a, b, th];
  });
  for (const [o, c, a, b, th] of specs) {
    const door = ri(8, 11); if (b - a < door + 6) continue;
    const p = ri(a + 3, b - door - 2), mat = rand() < .5 ? 0 : 1, lo = c - (th >> 1) - 1;
    if (o === "h") rect(inter, lo, lo + th + 1, p, p + door - 1, mat); else rect(inter, p, p + door - 1, lo, lo + th + 1, mat);
  }
  for (const [a, b, c, e] of rooms) for (const [cy, cx] of [[a, b], [a, e], [c, b], [c, e]])
    if (rand() < .25) { const k = ri(3, 6); rect(inter, cy - (k >> 1), cy + (k >> 1), cx - (k >> 1), cx + (k >> 1), 3); }
  for (let i = 0; i < S * S; i++) if (foot[i]) m[i] = inter[i];
  const big = rooms.filter(r => r[2] - r[0] > 22 && r[3] - r[1] > 22);
  if (big.length) {
    const [a, b, c, e] = big[ri(0, big.length)];
    let sh = ri(15, 20), sw = ri(20, 25); if (rand() < .5) [sh, sw] = [sw, sh];
    sh = Math.min(sh, c - a); sw = Math.min(sw, e - b);
    const sy = rand() < .5 ? a : c - sh, sx = rand() < .5 ? b : e - sw, th = 3;
    rect(m, sy, sy + sh, sx, sx + sw, 3, foot); rect(m, sy + th, sy + sh - th, sx + th, sx + sw - th, 0, foot);
  }
  const et = ri(2, 4), edge = new Uint8Array(S * S), ey = [], ex = [];
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    if (!foot[y * S + x]) continue;
    let inside = true;
    for (let dy = -et; dy <= et && inside; dy++) for (let dx = -et; dx <= et; dx++) { const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= S || xx >= S || !foot[yy * S + xx]) { inside = false; break; } }
    if (!inside) { edge[y * S + x] = 1; ey.push(y); ex.push(x); }
  }
  const em = rand() < .6 ? 3 : 2;
  for (let i = 0; i < S * S; i++) if (edge[i]) m[i] = em;
  for (let n = ri(3, 8); n > 0; n--) { const i = ri(0, ey.length), L = ri(8, 20); rect(m, ey[i] - (L >> 1), ey[i] + (L >> 1) - 1, ex[i] - (L >> 1), ex[i] + (L >> 1) - 1, 2, edge); }
  const j = ri(0, ey.length); rect(m, ey[j] - 5, ey[j] + 4, ex[j] - 5, ex[j] + 4, 1, edge);
  return { m, foot };
}

// ---------- physics teacher (same as physics.py) ----------
function simulate(mat, rx, ry) {
  const out = new Float32Array(S * S);
  let maxd = 0; for (const [cx, cy] of [[0, 0], [S - 1, 0], [0, S - 1], [S - 1, S - 1]]) maxd = Math.max(maxd, Math.hypot(cx - rx, cy - ry));
  const K = Math.ceil(maxd / 0.5) + 1, k0 = 20 * Math.log10(2400) - 27.55;
  const rint = v => { const f = Math.floor(v), r = v - f; return r > .5 ? f + 1 : r < .5 ? f : (f % 2 ? f + 1 : f); };
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const dx = x - rx, dy = y - ry; let prev = mat[ry * S + rx], loss = 0;
    for (let k = 1; k < K; k++) {
      const t = k / (K - 1), m = mat[rint(ry + t * dy) * S + rint(rx + t * dx)];
      if (m !== prev && m > 0) loss += LOSS[m];
      prev = m;
    }
    const d = Math.max(Math.hypot(dx, dy) * 0.1, 0.3);
    out[y * S + x] = Math.min(DMAX, Math.max(DMIN, 20 - (k0 + 30 * Math.log10(d)) - loss));
  }
  return out;
}

// ---------- neural network (TensorFlow.js) ----------
let W = {}, depth = 4;
async function loadNet() {
  const man = await (await fetch("manifest.json")).json();
  const res = await fetch("weights.txt"), total = man.b64_bytes;
  const reader = res.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; $("ovBar").style.width = Math.min(100, got / total * 100) + "%"; $("ovP").textContent = `Loading · ${Math.round(Math.min(100, got / total * 100))}%`; }
  const txt = new Uint8Array(got); let o = 0; for (const p of parts) { txt.set(p, o); o += p.length; }
  const bin = atob(new TextDecoder().decode(txt).trim()), buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  const h = new Uint16Array(buf.buffer), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) { const v = h[i], s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 31, mn = v & 1023; f[i] = e === 0 ? s * mn * 2 ** -24 : e === 31 ? (mn ? NaN : s * Infinity) : s * (1 + mn / 1024) * 2 ** (e - 15); }
  depth = man.depth;
  for (const t of man.tensors) { const n = t.shape.reduce((a, b) => a * b, 1); W[t.name] = tf.tensor(f.subarray(t.offset, t.offset + n), t.shape); }
  $("ovP").textContent = "Almost ready…";
  try { await tf.setBackend("webgl"); } catch (e) { await tf.setBackend("cpu"); }
  await tf.ready();
  await predictRaw(new Uint8Array(S * S), 64, 64);          // warm-up: compiles GPU shaders once
}
const conv = (x, w, b, stride = 1) => {
  const k = w.shape[0]; if (k === 3) x = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]]);
  let y = tf.conv2d(x, w, stride, "valid"); return b ? tf.add(y, b) : y;
};
const resblock = (x, p) => {
  let h = tf.leakyRelu(conv(x, W[p + ".c0.w"], W[p + ".c0.b"]), 0.2);
  h = conv(h, W[p + ".c1.w"], W[p + ".c1.b"]);
  const s = W[p + ".skip.w"] ? conv(x, W[p + ".skip.w"]) : x;
  return tf.leakyRelu(tf.add(h, s), 0.2);
};
function forward(x) {
  const skips = [resblock(x, "stem")];
  for (let i = 0; i < depth; i++) skips.push(resblock(conv(skips[skips.length - 1], W[`down${i}.pool.w`], null, 2), `down${i}`));
  let h = resblock(skips.pop(), "mid");
  for (let i = 0; i < depth; i++) { const sk = skips.pop(); h = tf.image.resizeBilinear(h, [sk.shape[1], sk.shape[2]], false, true); h = resblock(tf.concat([h, sk], 3), `up${i}`); }
  return conv(h, W["head.w"], W["head.b"]);
}
function encode(mat, rx, ry) {
  const a = new Float32Array(S * S * 3), D = Math.SQRT2 * S;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const i = y * S + x, d2 = (x - rx) ** 2 + (y - ry) ** 2;
    a[i * 3] = LOSS[mat[i]] / 18; a[i * 3 + 1] = Math.exp(-d2 / 8); a[i * 3 + 2] = Math.sqrt(d2) / D;
  }
  return a;
}
async function predictRaw(mat, rx, ry) {
  const y = tf.tidy(() => forward(tf.tensor4d(encode(mat, rx, ry), [1, S, S, 3])));
  const v = await y.data(); y.dispose(); return v;
}
async function predict(mat, rx, ry) {
  const v = await predictRaw(mat, rx, ry), out = new Float32Array(S * S);
  for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, v[i])) * (DMAX - DMIN) + DMIN;
  return out;
}

// ---------- real floor plan image -> material grid ----------
// 1. dark lines = ink  2. fill narrow enclosed white strips (hollow double-line walls)
// 3. opening removes thin strokes (furniture, text, door swings, dimension lines)
// 4. keep components connected to the main wall network  5. wall thickness -> material
// 6. crop to the plan and fit it to the 128-cell grid
function edt(bin, W, H) {             // exact Euclidean distance to nearest 0 pixel (Felzenszwalb)
  const INF = 1e20, f = new Float64Array(Math.max(W, H)), d = new Float64Array(Math.max(W, H)), v = new Int32Array(Math.max(W, H)), z = new Float64Array(Math.max(W, H) + 1);
  const out = new Float32Array(W * H);
  const pass = n => { let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < n; q++) { let s; do { const p = v[k]; s = ((f[q] + q * q) - (f[p] + p * p)) / (2 * q - 2 * p); if (s <= z[k]) k--; else break; } while (k >= 0); k++; v[k] = q; z[k] = s; z[k + 1] = INF; }
    k = 0; for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const p = v[k]; d[q] = (q - p) * (q - p) + f[p]; } };
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) f[y] = bin[y * W + x] ? INF : 0; pass(H); for (let y = 0; y < H; y++) out[y * W + x] = d[y]; }
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) f[x] = out[y * W + x]; pass(W); for (let x = 0; x < W; x++) out[y * W + x] = Math.sqrt(d[x]); }
  return out;
}
function morph(bin, W, H, k, erode) {  // square erosion/dilation via running sums, O(1) per pixel
  const r = k >> 1, tmp = new Uint8Array(W * H), out = new Uint8Array(W * H), ps = new Int32Array(Math.max(W, H) + 1);
  const run = (get, set, n) => { ps[0] = 0; for (let i = 0; i < n; i++) ps[i + 1] = ps[i] + get(i);
    for (let i = 0; i < n; i++) { const a = Math.max(0, i - r), b = Math.min(n, i - r + k), s = ps[b] - ps[a]; set(i, erode ? (s === k && i - r >= 0 && i - r + k <= n ? 1 : 0) : (s > 0 ? 1 : 0)); } };
  for (let y = 0; y < H; y++) run(i => bin[y * W + i], (i, v) => { tmp[y * W + i] = v; }, W);
  for (let x = 0; x < W; x++) run(i => tmp[i * W + x], (i, v) => { out[i * W + x] = v; }, H);
  return out;
}
const opening = (bin, W, H, k) => morph(morph(bin, W, H, k, true), W, H, k, false);
function components(bin, W, H, diag) { // labels + sizes for pixels where bin is 1
  const lab = new Int32Array(W * H), size = [0], st = new Int32Array(W * H); let n = 0;
  for (let i = 0; i < W * H; i++) if (bin[i] && !lab[i]) {
    n++; let top = 0, cnt = 0; st[top++] = i; lab[i] = n;
    while (top) { const j = st[--top], y = (j / W) | 0, x = j - y * W; cnt++;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { if ((!dx && !dy) || (!diag && dx && dy)) continue; const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= H || xx >= W) continue; const q = yy * W + xx; if (bin[q] && !lab[q]) { lab[q] = n; st[top++] = q; } } }
    size.push(cnt);
  }
  return { lab, size, n };
}
function localMax(src, W, H, r) {   // separable max filter
  const t = new Uint8Array(W * H), o = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let m = 0; const a = Math.max(0, x - r), b = Math.min(W - 1, x + r); for (let k = a; k <= b; k++) { const v = src[y * W + k]; if (v > m) m = v; } t[y * W + x] = m; }
  for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) { let m = 0; const a = Math.max(0, y - r), b = Math.min(H - 1, y + r); for (let k = a; k <= b; k++) { const v = t[k * W + x]; if (v > m) m = v; } o[y * W + x] = m; }
  return o;
}
function boxBlur(src, W, H, r) {      // separable running-mean blur
  const t = new Float32Array(W * H), o = new Float32Array(W * H);
  for (let y = 0; y < H; y++) { let s = 0, n = 0; for (let x = 0; x <= Math.min(W - 1, r); x++) { s += src[y * W + x]; n++; }
    for (let x = 0; x < W; x++) { t[y * W + x] = s / n; const add = x + r + 1, del = x - r; if (add < W) { s += src[y * W + add]; n++; } if (del >= 0) { s -= src[y * W + del]; n--; } } }
  for (let x = 0; x < W; x++) { let s = 0, n = 0; for (let y = 0; y <= Math.min(H - 1, r); y++) { s += t[y * W + x]; n++; }
    for (let y = 0; y < H; y++) { o[y * W + x] = s / n; const add = y + r + 1, del = y - r; if (add < H) { s += t[add * W + x]; n++; } if (del >= 0) { s -= t[del * W + x]; n--; } } }
  return o;
}
function imageToMaterial(img, cropped = false) {
  const sc = 1024 / Math.max(img.width, img.height), W = Math.max(1, Math.round(img.width * sc)), H = Math.max(1, Math.round(img.height * sc)), N = Math.max(W, H);
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, W, H); g.drawImage(img, 0, 0, W, H);
  const px = g.getImageData(0, 0, W, H).data, gray = new Uint8Array(W * H), hist = new Float64Array(256);
  for (let i = 0; i < W * H; i++) gray[i] = (px[i * 4] * 77 + px[i * 4 + 1] * 150 + px[i * 4 + 2] * 29) >> 8;
  // screenshots: the plan sits on a light page inside a browser window, dock, chat apps... crop to the largest light area first
  let ringLight = 0, ringN = 0; for (let x = 0; x < W; x++) for (const y of [0, H - 1]) { ringN++; if (gray[y * W + x] >= 200) ringLight++; }
  for (let y = 0; y < H; y++) for (const x of [0, W - 1]) { ringN++; if (gray[y * W + x] >= 200) ringLight++; }
  if (!cropped && ringLight / ringN < 0.6) {
    const light = new Uint8Array(W * H); for (let i = 0; i < W * H; i++) light[i] = gray[i] >= 200 ? 1 : 0;
    const lc = components(light, W, H, false); let big = 0; for (let k = 1; k <= lc.n; k++) if (lc.size[k] > lc.size[big] || !big) big = k;
    if (big && lc.size[big] > 0.12 * W * H) {
      let x0 = W, x1 = 0, y0 = H, y1 = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (lc.lab[y * W + x] === big) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (bw * bh < 0.85 * W * H && bw * bh > 0.15 * W * H) {
        const cc = document.createElement("canvas"); cc.width = Math.round(bw / sc); cc.height = Math.round(bh / sc);
        cc.getContext("2d").drawImage(img, x0 / sc, y0 / sc, bw / sc, bh / sc, 0, 0, cc.width, cc.height);
        const r = imageToMaterial(cc, true); if (r) r.dbg.crop = [x0, y0, bw, bh]; return r;
      }
    }
  }
  // dark-background drawings (blueprints, night mode): flip so walls are the dark ink
  const ring = []; for (let x = 0; x < W; x += 2) ring.push(gray[x], gray[(H - 1) * W + x]); for (let y = 0; y < H; y += 2) ring.push(gray[y * W], gray[y * W + W - 1]);
  ring.sort((p, q) => p - q);
  if (ring[ring.length >> 1] < 110) for (let i = 0; i < W * H; i++) gray[i] = 255 - gray[i];
  // uneven lighting (phone photos, scans, shaded brochures): divide by the local paper brightness
  { const r = Math.max(8, Math.round(0.03 * N)), bg = localMax(gray, W, H, r), smp = [];
    for (let i = 0; i < W * H; i += 13) smp.push(bg[i]); smp.sort((p, q) => p - q);
    if (!window.__noFlat && smp[Math.floor(smp.length * 0.9)] - smp[Math.floor(smp.length * 0.1)] > 25) {
      const sm = boxBlur(bg, W, H, r);
      for (let i = 0; i < W * H; i++) gray[i] = Math.min(255, Math.round(gray[i] * 255 / Math.max(40, sm[i])));
    } }
  for (let i = 0; i < W * H; i++) hist[gray[i]]++;
  const otsu = hi => { let n = 0, sum = 0, sumB = 0, wB = 0, best = -1, t = hi >> 1; for (let i = 0; i <= hi; i++) { n += hist[i]; sum += i * hist[i]; }
    for (let i = 0; i < hi; i++) { wB += hist[i]; if (!wB) continue; const wF = n - wB; if (!wF) break; sumB += i * hist[i]; const mB = sumB / wB, mF = (sum - sumB) / wF, b = wB * wF * (mB - mF) ** 2; if (b > best) { best = b; t = i; } } return t; };
  let th = otsu(255);
  // coloured or textured floors: if too much of the page reads as ink, split again inside the dark part (walls are the darkest)
  for (let it = 0; it < 2; it++) { let n = 0; for (let i = 0; i <= th; i++) n += hist[i]; if (n / (W * H) < 0.22) break; th = otsu(th); }
  const dark = new Uint8Array(W * H), white = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) { dark[i] = gray[i] <= th ? 1 : 0; white[i] = 1 - dark[i]; }
  // 2. fill hollow walls: enclosed white regions that are never wider than ~1.8% of the plan
  const wc = components(white, W, H, false), dtw = edt(white, W, H), maxd = new Float32Array(wc.n + 1), onEdge = new Uint8Array(wc.n + 1);
  for (let i = 0; i < W * H; i++) { const l = wc.lab[i]; if (l && dtw[i] > maxd[l]) maxd[l] = dtw[i]; }
  for (let x = 0; x < W; x++) { onEdge[wc.lab[x]] = 1; onEdge[wc.lab[(H - 1) * W + x]] = 1; }
  for (let y = 0; y < H; y++) { onEdge[wc.lab[y * W]] = 1; onEdge[wc.lab[y * W + W - 1]] = 1; }
  const solid = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) { const l = wc.lab[i]; solid[i] = dark[i] || (l && !onEdge[l] && maxd[l] <= 0.013 * N) ? 1 : 0; }
  // 3. drop thin strokes  4. keep the wall network
  let walls = opening(solid, W, H, Math.max(3, Math.round(0.0055 * N)));
  const cc = components(walls, W, H, true); let big = 0; for (let k = 1; k <= cc.n; k++) big = Math.max(big, cc.size[k]);
  for (let i = 0; i < W * H; i++) if (walls[i] && cc.size[cc.lab[i]] < 0.06 * big) walls[i] = 0;
  // 5. thickness classes relative to the typical wall
  const dt = edt(walls, W, H), th2 = [];
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x, v = dt[i]; if (v <= 1) continue;
    if (v >= dt[i - 1] && v >= dt[i + 1] && v >= dt[i - W] && v >= dt[i + W] && v >= dt[i - W - 1] && v >= dt[i - W + 1] && v >= dt[i + W - 1] && v >= dt[i + W + 1]) th2.push(2 * v); }
  if (th2.length < 20) return null;
  th2.sort((a, b) => a - b); const m = th2[th2.length >> 1];
  const o1 = opening(walls, W, H, Math.max(1, Math.round(0.55 * m))), o2 = opening(walls, W, H, Math.max(1, Math.round(0.85 * m))), o3 = opening(walls, W, H, Math.max(1, Math.round(2.4 * m)));
  const cls = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) if (walls[i]) cls[i] = o3[i] ? 1 : o2[i] ? 3 : o1[i] ? 2 : 1;   // solid blocks wider than any wall = joinery
  // 6. crop and fit: plan's long side -> 120 cells
  let x0 = W, x1 = 0, y0 = H, y1 = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (walls[y * W + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const cell = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 120, ox = (S - (x1 - x0 + 1) / cell) / 2, oy = (S - (y1 - y0 + 1) / cell) / 2;
  const cnt = new Float32Array(S * S * 4), ink = new Float32Array(S * S);   // ink: share of non-wall drawing (glazing lines, door swings, text)
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const cx = Math.min(S - 1, Math.max(0, Math.floor((x - x0) / cell + ox))), cy = Math.min(S - 1, Math.max(0, Math.floor((y - y0) / cell + oy))), k = cls[y * W + x];
    cnt[(cy * S + cx) * 4 + k]++; if (!k && dark[y * W + x]) ink[cy * S + cx]++;
  }
  for (let i = 0; i < S * S; i++) { const t = cnt[i * 4] + cnt[i * 4 + 1] + cnt[i * 4 + 2] + cnt[i * 4 + 3]; ink[i] = t ? ink[i] / t : 0; }
  const mat = new Uint8Array(S * S);
  for (let i = 0; i < S * S; i++) { const a = cnt[i * 4], w1 = cnt[i * 4 + 1], w2 = cnt[i * 4 + 2], w3 = cnt[i * 4 + 3], tw = w1 + w2 + w3;
    if (tw / Math.max(1, a + tw) > 0.3) mat[i] = w3 >= w2 && w3 >= w1 ? 3 : w2 >= w1 ? 2 : 1; }
  // windows: thin glazing lines bridging two wall ends read as glass (brick class), not as holes
  const glass = [];
  for (const [n1, n2, st1, st2] of [[S, S, S, 1], [S, S, 1, S]]) for (let a = 0; a < n1; a++) {
    let b = 0;
    while (b < n2) {
      if (!mat[a * st1 + b * st2]) { b++; continue; }
      let e = b + 1; while (e < n2 && mat[a * st1 + e * st2]) e++;      // end of this wall run
      let f = e; while (f < n2 && !mat[a * st1 + f * st2] && ink[a * st1 + f * st2] >= 0.03) f++;
      if (f < n2 && f > e && f - e <= 30 && mat[a * st1 + f * st2]) for (let g = e; g < f; g++) glass.push(a * st1 + g * st2);
      b = e;
    }
  }
  for (const i of glass) mat[i] = 2;
  // full-resolution drawing for display: walls in material colours, other ink (labels, furniture) faint
  const aw = x1 - x0 + 1, ah = y1 - y0 + 1, ac = document.createElement("canvas"); ac.width = aw; ac.height = ah;
  const actx = ac.getContext("2d"), ai2 = actx.createImageData(aw, ah), ad = ai2.data, COL = [null, [180, 156, 200], [108, 88, 120], [42, 23, 51]];
  for (let y = 0; y < ah; y++) for (let x = 0; x < aw; x++) { const i = (y + y0) * W + x + x0, o = (y * aw + x) * 4, k = cls[i];
    if (k) { ad[o] = COL[k][0]; ad[o + 1] = COL[k][1]; ad[o + 2] = COL[k][2]; ad[o + 3] = 255; }
    else if (dark[i]) { ad[o] = 42; ad[o + 1] = 23; ad[o + 2] = 51; ad[o + 3] = 60; } }
  actx.putImageData(ai2, 0, 0);
  return { mat, ink, art: { canvas: ac, gx: ox, gy: oy, gw: aw / cell, gh: ah / cell }, dbg: { th, m, dark: dark.reduce((p, q) => p + q, 0) / (W * H) } };
}
