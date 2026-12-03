"""Export wifi_unet.pth for the browser app (TensorFlow.js).
BatchNorm is folded into the preceding conv; weights saved as float16 in HWIO layout.
    python export_web.py --weights wifi_unet.pth --out web/
"""
import argparse, json, os
import numpy as np
import torch
from model import load_model, make_input


def fold(conv, bn=None):
    w = conv.weight.detach().double()
    b = torch.zeros(w.shape[0], dtype=torch.float64) if conv.bias is None else conv.bias.detach().double()
    if bn is not None:
        s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        w = w * s[:, None, None, None]
        b = (b - bn.running_mean.double()) * s + bn.bias.double()
    return w.detach().permute(2, 3, 1, 0).float().numpy(), b.detach().float().numpy()  # OIHW -> HWIO


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="wifi_unet.pth"); ap.add_argument("--out", default="web")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net = load_model(a.weights)
    tensors, manifest = [], []

    def add(name, arr):
        off = sum(t.size for t in tensors)
        tensors.append(arr.astype(np.float16).ravel())
        manifest.append({"name": name, "shape": list(arr.shape), "offset": off})

    def resblock(prefix, rb):
        for i, (c, bn) in enumerate([(rb.body[0], rb.body[1]), (rb.body[3], rb.body[4])]):
            w, b = fold(c, bn); add(f"{prefix}.c{i}.w", w); add(f"{prefix}.c{i}.b", b)
        if not isinstance(rb.skip, torch.nn.Identity):
            add(f"{prefix}.skip.w", fold(rb.skip)[0])

    resblock("stem", net.stem)
    for i, d in enumerate(net.downs):
        add(f"down{i}.pool.w", fold(d.pool)[0]); resblock(f"down{i}", d.block)
    resblock("mid", net.mid)
    for i, u in enumerate(net.ups):
        resblock(f"up{i}", u.block)
    w, b = fold(net.head); add("head.w", w); add("head.b", b)

    blob = np.concatenate(tensors)
    import base64
    b64 = base64.b64encode(blob.tobytes())
    open(os.path.join(a.out, "weights.txt"), "wb").write(b64)        # artifacts serve text, not .bin
    json.dump({"depth": len(net.downs), "b64_bytes": len(b64), "tensors": manifest},
              open(os.path.join(a.out, "manifest.json"), "w"))

    # reference pair for checking the JS forward pass
    from floorplan import generate_floorplan, random_router
    rng = np.random.default_rng(123); m, f = generate_floorplan(rng); r = random_router(rng, m, f)
    x = make_input(m, r)
    with torch.no_grad():
        y = net(torch.from_numpy(x)[None])[0, 0].numpy()
    json.dump({"material": m.ravel().tolist(), "router": list(r), "out": np.round(y, 5).ravel().tolist()},
              open(os.path.join(a.out, "reference.json"), "w"))
    print(f"{len(manifest)} tensors, {blob.size/1e6:.2f}M params, {blob.nbytes/1e6:.1f} MB -> {a.out}")
