"""AI vs physics on a real plan grid (.npy from the plan reader) at many router positions."""
import sys, numpy as np
from model import load_model, predict
from physics import simulate
mat = np.load(sys.argv[2]); rng = np.random.default_rng(0)
ys, xs = np.nonzero(mat == 0); keep = (xs > 15) & (xs < 112) & (ys > 15) & (ys < 112)
idx = rng.choice(np.nonzero(keep)[0], 30, replace=False)
for w in sys.argv[1].split(","):
    net = load_model(w)
    e = [np.abs(predict(net, mat, (xs[i], ys[i])) - simulate(mat, (xs[i], ys[i]))).mean() for i in idx]
    print(f"{w}: real-plan MAE {np.mean(e):.2f} dB over 30 router spots")
