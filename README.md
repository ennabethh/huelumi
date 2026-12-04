<p align="center"><img src="brand/huelumi-logo.png" width="420" alt="Huelumi"></p>

# Huelumi

A website for planning home Wi-Fi and network points before renovation. It runs in the browser at https://huelumi.vercel.app.

## Functions

- Load a floor plan from an image, screenshot, photo or PDF, or start from a template (HDB, condo and landed).
- Add more levels and set the width of the home.
- Edit walls and mark structural or shelter walls.
- Place the main router, ceiling access points and mesh nodes, or use "Find the best spot".
- View estimated Wi-Fi coverage as a heat map and as a signal reading for each room.
- Add smart devices and data points (doorbell, camera, smart lock, TV, hub, LAN point) and check the signal at each one.
- Choose the Wi-Fi need (browsing, video calls, 4K and gaming) and the router strength.
- Download a contractor handover sheet as a PDF or image. It has a layout drawing for each level, an equipment schedule, a Cat6 cable schedule and a bill of materials.
- Save setups in the browser, copy a share link, or download an image of the plan.
- Ask questions in the Twinkle chat.

## Files

- `index.html`, `manifest.json`, `weights.txt`, `logo.png`: the website
- `api/twinkle.js`: server function for the Twinkle chat (needs a `GROQ_API_KEY` environment variable on Vercel)
- `project/`: model training and build scripts
- `brand/`: logo files
