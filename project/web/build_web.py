"""Build the Huelumi web app.
web/page.template.html + web/core.js + brand mark  ->  web/index.html (claude.ai) and site/ (any static host)."""
import os, shutil, urllib.parse
import numpy as np

# soft signal ramp in the logo colours: dead (plum mist) -> lime -> amber -> rose (strong)
# signal ramp in logo-inspired colours, one clear colour per quality band (bands meet at -85/-75/-67/-60/-50 dBm):
# dead = plum grey, weak = periwinkle, fair = lime, good = sunny yellow, very good = amber, excellent = rose
STOPS = [(0.00, "#a097a7"), (0.075, "#a99fb0"), (0.095, "#b3b0f2"), (0.235, "#bebbf6"),
         (0.262, "#d2ea93"), (0.370, "#dcf0a6"), (0.395, "#ffe68e"), (0.488, "#ffdd7c"),
         (0.512, "#ffc672"), (0.655, "#ffb96c"), (0.680, "#ffa99a"), (1.000, "#ff97ad")]
hx = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]
t = np.linspace(0, 1, 256)
lut = np.stack([np.interp(t, [a for a, _ in STOPS], [hx(c)[j] for _, c in STOPS]) for j in range(3)], 1)
lut = lut.round().astype(np.uint8).tobytes().hex()
samples = open("web/samples.json").read()
mark = open("brand/huelumi-mark.svg").read().replace(' width="512" height="512"', "")
fav = "data:image/svg+xml," + urllib.parse.quote(" ".join(mark.split()))
inline_mark = mark.replace('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">', '<svg viewBox="0 0 64 64" aria-hidden="true">')
s = open("web/page.template.html").read()
s = (s.replace("__CORE__", open("web/core.js").read()).replace("__TURBO__", lut).replace("__SAMPLES__", samples)
      .replace("__FAVICON__", fav).replace("__MARK__", inline_mark))
open("web/index.html", "w").write(s)
print("web/index.html", len(s) // 1024, "KB")

os.makedirs("site", exist_ok=True)
i = s.index("<nav ")
full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<meta name="description" content="Huelumi is a pre-renovation home network planner: place ceiling access points, mesh nodes, LAN points and smart devices on your floor plan, check the Wi-Fi in every room, and export a contractor handover sheet.">\n'
        + s[:i] + '</head>\n<body>\n' + s[i:] + '\n</body>\n</html>\n')
open("site/index.html", "w").write(full)
for f in ["manifest.json", "weights.txt"]:
    shutil.copy(os.path.join("web", f), os.path.join("site", f))
shutil.copy("brand/huelumi-mark.png", "site/logo.png")
open("site/.nojekyll", "w").close()
print("site/ ready:", sorted(os.listdir("site")))
