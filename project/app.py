"""Huelumi Gradio demo: click anywhere on the plan to move the router."""
import time
import numpy as np, cv2, gradio as gr, torch
from matplotlib import colormaps
from floorplan import generate_floorplan, random_router
from physics import simulate
from model import load_model, predict
from real_plan import image_to_material

torch.set_num_threads(2)
NET = load_model("wifi_unet.pth")
SCALE = 4                                                  # 128 px map -> 512 px display
LAYOUTS = {f"Synthetic flat #{i}": i for i in range(1, 9)}
TURBO = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def render(mat, dbm, router):
    rgb = TURBO[np.clip((dbm + 90) / 60 * 255, 0, 255).astype(np.uint8)]
    rgb[mat > 0] = (np.array([[0, 0, 0], [200, 200, 200], [120, 120, 120], [20, 20, 20]])[mat[mat > 0]])
    rgb = cv2.resize(rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    c = (int(router[0] * SCALE + SCALE // 2), int(router[1] * SCALE + SCALE // 2))
    cv2.circle(rgb, c, 9, (255, 255, 255), -1); cv2.circle(rgb, c, 9, (0, 0, 0), 2)
    return rgb


def run(mat, x, y, compare):
    t = time.perf_counter(); dbm = predict(NET, mat, (x, y)); ms = (time.perf_counter() - t) * 1000
    info = (f"U-Net: {ms:.1f} ms on CPU · coverage ≥ -67 dBm (video calls): {(dbm >= -67).mean():.0%} · "
            f"dead zones < -80 dBm: {(dbm < -80).mean():.0%}")
    phys = None
    if compare:
        t = time.perf_counter(); gt = simulate(mat, (x, y)); pms = (time.perf_counter() - t) * 1000
        info += f"\nPhysics solver: {pms:.0f} ms · MAE vs U-Net: {np.abs(gt - dbm).mean():.2f} dBm"
        phys = render(mat, gt, (x, y))
    return render(mat, dbm, (x, y)), phys, info


def load_layout(name, upload):
    if upload is not None:
        mat = image_to_material(upload[:, :, ::-1].copy())  # RGB -> BGR
    else:
        rng = np.random.default_rng(LAYOUTS.get(name, int(time.time())))
        m, f = generate_floorplan(rng); mat = m
    ys, xs = np.nonzero(mat == 0)
    i = np.argmin((xs - 64) ** 2 + (ys - 64) ** 2)          # start near the centre, in open air
    return mat, int(xs[i]), int(ys[i])


with gr.Blocks(title="Huelumi") as demo:
    gr.Markdown("# 📶 Huelumi\nA U-Net that approximates a multi-wall RF path-loss simulator. "
                "**Click the heatmap to move the router.** Black = reinforced concrete / bomb shelter, "
                "dark grey = brick/glass, light grey = drywall/door.")
    mat = gr.State()
    with gr.Row():
        layout = gr.Dropdown(list(LAYOUTS) + ["Random new layout"], value="Synthetic flat #1", label="Floor plan")
        upload = gr.Image(label="…or upload a floor plan image (dark lines = walls)", type="numpy", height=150)
        compare = gr.Checkbox(label="Compare with physics solver")
    with gr.Row():
        x = gr.Slider(0, 127, step=1, label="Router X"); y = gr.Slider(0, 127, step=1, label="Router Y")
    info = gr.Textbox(label="Stats", lines=2)
    with gr.Row():
        out = gr.Image(label="U-Net prediction (dBm, blue = weak, red = strong)", interactive=False)
        phys = gr.Image(label="Physics solver (ground truth)", interactive=False)

    def on_click(m, cmp, evt: gr.SelectData):
        cx, cy = min(evt.index[0] // SCALE, 127), min(evt.index[1] // SCALE, 127)
        return (cx, cy, *run(m, cx, cy, cmp))

    def on_layout(name, up, cmp):
        m, cx, cy = load_layout(name, up)
        return (m, cx, cy, *run(m, cx, cy, cmp))

    outs = [out, phys, info]
    for ev in (layout.change, upload.change, compare.change):
        ev(on_layout, [layout, upload, compare], [mat, x, y] + outs)
    out.select(on_click, [mat, compare], [x, y] + outs)
    for s in (x, y):
        s.release(run, [mat, x, y, compare], outs)
    demo.load(on_layout, [layout, upload, compare], [mat, x, y] + outs)

if __name__ == "__main__":
    demo.launch()
