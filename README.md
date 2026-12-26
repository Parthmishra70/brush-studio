# Brush Studio

A local web app for removing watermarks from videos using AI inpainting.

Upload a video, click the watermark once — SAM2 segments it precisely, LaMa inpaints every frame, and you get a clean video with audio intact.

---

## How it works

```
Video frame  →  SAM2 click-to-mask  →  LaMa inpaint  →  Clean frame
                (segments the exact      (fills the
                 watermark shape)         region)
```

**SAM2** (Segment Anything Model 2) lets you click directly on the watermark and get a pixel-perfect mask in under a second.

**LaMa** (Large Mask inpainting) reconstructs the hidden background behind the watermark, trained on millions of images to produce seamless results.

On **Apple Silicon (M1/M2/M3)** both models run on the Neural Engine via MPS — roughly 10× faster than CPU.

---

## Requirements

- Python 3.10+
- macOS / Linux / Windows
- ~400 MB disk for model checkpoints (downloaded automatically on first run)

---

## Quick start

**macOS / Linux**
```bash
git clone https://github.com/your-username/brush-studio.git
cd brush-studio
./run.sh
```

**Windows**
```bat
git clone https://github.com/your-username/brush-studio.git
cd brush-studio
run.bat
```

Then open **http://localhost:3000** in your browser.

The first run installs all Python packages and downloads both model checkpoints. Every run after that starts immediately.

---

## Usage

### SAM click mode (recommended)
1. Import your video — drag & drop onto the page or click **Import video**
2. Scrub to a frame where the watermark is clearly visible
3. Press **`S`** (or click the **SAM** tool in the left toolbar)
4. **Click once** directly on the watermark — a teal overlay shows the segmented region
5. Press **✓ Use this mask** to confirm, or **↺ Click again** if the mask missed
6. Click **Remove & export** — done in 2–3 minutes, audio is preserved

### Manual brush mode
1. Press **`B`** to switch to the brush tool
2. Paint over the watermark by dragging across it
3. Click **Remove & export**

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `S` | SAM click mode |
| `B` | Brush mode |
| `Space` | Play / pause |
| `←` / `→` | Previous / next frame |
| `Ctrl+Z` | Undo stroke |
| `Ctrl+Shift+Z` | Redo stroke |

---

## Project structure

```
brush-studio/
├── server.py              # Python HTTP server — all API routes
├── lama_inpaint/
│   ├── model_store.py     # LaMa checkpoint download & verification
│   ├── processing.py      # Crop / pad / composite pipeline
│   └── runtime.py         # TorchScript inference (MPS / CUDA / CPU)
├── web/
│   ├── index.html         # Single-page UI
│   ├── app.js             # All frontend logic
│   └── style.css          # Dark-mode styles
├── checkpoints/           # SAM2 checkpoint lives here (gitignored)
├── data/                  # Per-session uploads & exports (gitignored)
├── requirements.txt       # Python deps (after requirements-torch.txt)
├── requirements-torch.txt # PyTorch wheel (MPS / CPU / CUDA)
├── run.sh                 # One-command start for macOS / Linux
└── run.bat                # One-command start for Windows
```

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/upload` | Upload a video (binary body, `X-Filename` header) |
| `GET`  | `/api/session/:id` | Session metadata |
| `GET`  | `/api/session/:id/frame/:n` | JPEG frame at index n |
| `GET`  | `/api/session/:id/strokes` | Saved brush strokes |
| `POST` | `/api/session/:id/strokes` | Save brush strokes |
| `POST` | `/api/session/:id/sam` | SAM2 click — body: `{x, y, frame}` (0–1 normalised) |
| `GET`  | `/api/session/:id/detect` | Auto-detect watermark bbox |
| `POST` | `/api/session/:id/process` | Start inpainting job |
| `GET`  | `/api/session/:id/job` | Poll job progress |
| `POST` | `/api/session/:id/cancel` | Cancel running job |
| `GET`  | `/api/session/:id/output` | Download cleaned video |
| `GET`  | `/api/info` | Server info — device, SAM2 availability |

---

## Docker

```bash
docker compose up
```

Opens on **http://localhost:3000**. The `data/` folder is mounted as a volume so sessions survive restarts.

---

## Models & licences

| Model | Licence | Source |
|-------|---------|--------|
| LaMa | Apache 2.0 | [Sanster/IOPaint](https://github.com/Sanster/IOPaint) |
| SAM2 tiny | Apache 2.0 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution.

---

## Device performance

| Hardware | Inference speed | Notes |
|----------|----------------|-------|
| Apple M1/M2/M3 (MPS) | ~10 frames/sec | Recommended |
| NVIDIA GPU (CUDA) | ~15–25 frames/sec | Set `device=cuda` in server.py |
| CPU only | ~1 frame/sec | Works, slow for long videos |

A 23-second / 1398-frame reel takes about **2–3 minutes** on an M3 Air.
