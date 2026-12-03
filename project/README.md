---
title: Huelumi
emoji: 📶
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
---

# Huelumi

A residual U-Net, written in PyTorch and trained from scratch, that takes a floor plan
(wall materials) and a router position and predicts the Wi-Fi signal heatmap in dBm.
It was trained to imitate a COST-231-style multi-wall path-loss simulator on 5,000
procedurally generated HDB-style flats.

## Files
| file | what it does |
|---|---|
| `floorplan.py` | procedural flats: BSP rooms, drywall/brick/concrete walls, doors, columns, glass windows, concrete bomb shelter |
| `physics.py` | ground-truth solver: one ray per pixel, log-distance path loss (n=3) + per-wall-crossing losses |
| `make_dataset.py` | builds `data/wifi_5000.npz` (multiprocessing) |
| `model.py` | input encoding (walls / router blob / distance), residual U-Net, L1 + Sobel loss |
| `train.py` | training (flip/rot90 augmentation, OneCycle, AMP on GPU), keeps best checkpoint |
| `benchmark.py` | speed and MAE on 300 brand-new layouts, including MAE in concrete-shadow regions |
| `real_plan.py` | real floor plan image → 128×128 material mask (+ editable PNG) |
| `app.py` | Gradio demo: click to move router, optional side-by-side with the physics solver |
| `Huelumi_colab.ipynb` | everything above in one notebook for a free T4 |

## Physics model
- Grid: 128×128, 1 px = 0.1 m (12.8 m × 12.8 m).
- Materials: 0 air (0 dB), 1 drywall/wood door (3 dB), 2 brick/glass (6 dB), 3 reinforced concrete/shelter (18 dB); 5 GHz losses are in `physics.py`.
- RSS = 20 dBm − [40 dB + 30·log10(d)] − Σ wall losses, clipped to [−90, −30] dBm.
- Each wall counts once per crossing, not once per pixel, so thick walls aren't over-penalised.
- Rays: one per pixel instead of a fixed 360-ray fan, which leaves gaps far from the router.
- Not modelled: reflections, diffraction, furniture, multiple floors. The network can only be as realistic as its teacher.

## Run locally
```
pip install -r requirements.txt
python make_dataset.py --n 5000
python train.py --epochs 50
python benchmark.py
python app.py
```

## Deploy to Hugging Face Spaces
Create a Space (SDK: Gradio, CPU basic) and push `app.py floorplan.py physics.py model.py real_plan.py requirements.txt README.md wifi_unet.pth`.

## Results (20 epochs on a 4-core CPU; the notebook does 50 on a T4)
Measured by `benchmark.py` on 300 layouts the model never saw:

| metric | value |
|---|---|
| MAE, whole map | 2.26 dBm |
| MAE inside the flat | 2.22 dBm |
| MAE in concrete-shadow regions (≥18 dB of wall loss) | 3.06 dBm |
| 95th-percentile absolute error | 9.5 dBm |
| physics solver (vectorised NumPy) | 44 ms |
| U-Net, CPU, batch 1 | 16 ms (2.7× faster) |

Test MAE was still falling at epoch 20 (2.25 dBm), so a 50-epoch GPU run should do better.
The speed-up is modest because the teacher is already vectorised; it grows if the teacher
adds reflections or diffraction while the network's cost stays the same.

![benchmark](benchmark.png)
