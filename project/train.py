"""Train the U-Net:  python train.py --data data/wifi_5000.npz --epochs 50"""
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import WiFiUNet, PhysicsLoss, make_input, dbm_to_target, DBM_MAX, DBM_MIN


def build_tensors(npz):
    d = np.load(npz)
    X = np.stack([make_input(m, r) for m, r in zip(d["material"], d["router"])])
    Y = dbm_to_target(d["heatmap"].astype(np.float32))[:, None]
    return torch.from_numpy(X), torch.from_numpy(Y), d["material"]


def augment(x, y):
    """Random flips / 90-degree rotations of the whole batch: the physics is invariant to them,
    and every input channel is a spatial map, so input and target transform together."""
    k = int(torch.randint(4, (1,)))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if torch.rand(1) < 0.5:
        x, y = x.flip(3), y.flip(3)
    return x, y


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    err_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = net(x).clamp(0, 1)
        err_sum += (p - y).abs().sum().item() * (DBM_MAX - DBM_MIN)
        n += y.numel()
    return err_sum / n                                    # MAE in dBm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wifi_5000.npz")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--grad_w", type=float, default=2.0)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--out", default="wifi_unet.pth")
    ap.add_argument("--init", default=None, help="checkpoint to continue training from")
    a = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = [build_tensors(f) for f in a.data.split(",")]  # several datasets: comma-separated
    Xtr = torch.cat([X[:-a.n_test] for X, _, _ in parts]); Ytr = torch.cat([Y[:-a.n_test] for _, Y, _ in parts])
    Xte = torch.cat([X[-a.n_test:] for X, _, _ in parts]); Yte = torch.cat([Y[-a.n_test:] for _, Y, _ in parts])
    n_tr = len(Xtr)                                       # last n_test maps of each file are never trained on
    tr = DataLoader(TensorDataset(Xtr, Ytr), batch_size=a.bs, shuffle=True, drop_last=True)
    te = DataLoader(TensorDataset(Xte, Yte), batch_size=64)

    net = WiFiUNet(base=a.base).to(device)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=device)["state_dict"])
    crit = PhysicsLoss(a.grad_w).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    print(f"device={device} train={n_tr} test={len(Xte)} "
          f"params={sum(p.numel() for p in net.parameters())/1e6:.2f}M")

    hist, best = [], 1e9
    for ep in range(1, a.epochs + 1):
        net.train(); t0 = time.time(); tot = l1s = gs = 0.0
        for x, y in tr:
            x, y = augment(x.to(device, non_blocking=True), y.to(device, non_blocking=True))
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                pred = net(x)
            loss, l1, g = crit(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); l1s += l1.item(); gs += g.item()
        mae = evaluate(net, te, device)
        hist.append(dict(epoch=ep, loss=tot / len(tr), l1=l1s / len(tr), grad=gs / len(tr), test_mae_dbm=mae))
        print(f"ep {ep:3d}  loss {tot/len(tr):.4f}  (L1 {l1s/len(tr):.4f}, Sobel {gs/len(tr):.4f})  "
              f"test MAE {mae:.2f} dBm  [{time.time()-t0:.0f}s]", flush=True)
        if mae < best:
            best = mae
            torch.save({"state_dict": net.state_dict(), "cfg": {"base": a.base}, "test_mae_dbm": mae}, a.out)
    json.dump(hist, open("train_history.json", "w"), indent=1)
    print(f"best test MAE {best:.2f} dBm -> {a.out}")
