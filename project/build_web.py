"""Build the Huelumi web app.
web/page.template.html + web/core.js + brand mark  ->  web/index.html (claude.ai) and site/ (any static host)."""
import os, shutil, urllib.parse
import numpy as np
from matplotlib import colormaps

lut = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(np.uint8).tobytes().hex()
mark = open("brand/huelumi-mark.svg").read().replace(' width="512" height="512"', "")
fav = "data:image/svg+xml," + urllib.parse.quote(" ".join(mark.split()))
inline_mark = mark.replace('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">', '<svg viewBox="0 0 64 64" aria-hidden="true">')
s = open("web/page.template.html").read()
s = (s.replace("__CORE__", open("web/core.js").read()).replace("__TURBO__", lut)
      .replace("__FAVICON__", fav).replace("__MARK__", inline_mark))
open("web/index.html", "w").write(s)
print("web/index.html", len(s) // 1024, "KB")

os.makedirs("site", exist_ok=True)
i = s.index("<nav ")
full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<meta name="description" content="Huelumi shows the Wi-Fi signal in every room of your HDB flat and finds the best spot for your router.">\n'
        + s[:i] + '</head>\n<body>\n' + s[i:] + '\n</body>\n</html>\n')
open("site/index.html", "w").write(full)
for f in ["manifest.json", "weights.txt"]:
    shutil.copy(os.path.join("web", f), os.path.join("site", f))
shutil.copy("brand/huelumi-mark.png", "site/logo.png")
open("site/.nojekyll", "w").close()
print("site/ ready:", sorted(os.listdir("site")))
