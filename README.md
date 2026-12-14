# Chess-Vision: Image to 2D Chessboard, FEN Reconstructor & Analysis Studio

A complete Computer Vision and Deep Learning pipeline that takes a photo of a physical chessboard, detects all pieces with YOLOv8, reconstructs the 2D digital board and standard **FEN** notation, and integrates **Stockfish 17** for live position analysis.

> 📖 **Deep Technical Architecture Guide:** For an in-depth breakdown of all Computer Vision concepts, Projective Geometry, YOLOv8 Multi-Pass Zoom, 3D-to-2D spatial grounding, and Stockfish UCI integration, read [CV_AND_PIPELINE_ARCHITECTURE.md](CV_AND_PIPELINE_ARCHITECTURE.md).

![Chess-Vision Studio — AI Board Reconstruction & Stockfish Analysis](output/chessvision.png)
*Chess-Vision Studio: Interactive 2D chessboard & Stockfish eval bar (left) alongside YOLOv8 multi-pass piece detection and corner calibration (right).*

---

## 📁 Project Structure

```text
Chess-Vision/
├── .venv/                              # Python virtual environment (ignored in Git)
├── CV_AND_PIPELINE_ARCHITECTURE.md     # Technical deep-dive documentation
├── README.md                           # Project documentation
├── requirements.txt                    # All Python dependencies (CLI + Web Studio + YOLO)
├── app.py                              # Web Studio launcher (FastAPI + auto-open browser)
├── server.py                           # FastAPI backend API & Stockfish UCI integration
├── static/                             # Web Studio frontend (index.html, app.js, style.css, SVGs)
├── main.py                             # Standalone CV + FEN CLI & 3-window OpenCV GUI
├── image_to_fen.py                     # Standalone reconstruction pipeline module
├── train.py                            # Fine-tune YOLOv8 on merged dataset (dataset/data.yaml)
├── customTrain.py                      # Train YOLOv8 exclusively on custom v2 dataset (v2/data.yaml)
├── board_corners.json                  # Saved per-image 4-corner board calibrations
├── engine/stockfish/                   # Bundled Linux Stockfish binary (stockfish-linux-x86-64-universal)
├── models/
│   ├── best3.pt                        # Default fine-tuned YOLOv8 weights
│   ├── best2.pt                        # Previous fine-tuned checkpoint
│   ├── best.pt / best_v1.pt            # Baseline trained weights
│   └── custom.pt                       # Custom model trained on v2 dataset
├── dataset/                            # Merged YOLOv8 dataset (data.yaml, images/, labels/)
├── v2/                                 # Custom home-board dataset (data.yaml, train/, valid/)
├── runs/detect/                        # Saved YOLO training, validation, and prediction outputs
├── test_images/                        # Sample chessboard photos (image1.png, test4.png, etc.)
└── output/
    ├── chessvision.png                 # Web Studio UI screenshot
    └── reconstructed_board.png         # Saved side-by-side overlay + 2D board comparison
```

---

## ⚙️ Environment Setup (`.venv`)

All commands below assume you are in the repository root (`Chess-Vision/`).

### Linux / macOS

Create, activate, and install all dependencies in one sequence:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(If `.venv` already exists in the repo, just run `source .venv/bin/activate`.)*

### Windows

**PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> **Note (PowerShell execution policy):** If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell session first.

**Command Prompt (`cmd.exe`):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

> [!NOTE]
> **Stockfish Engine (Required for Web Studio Live Eval):** [server.py](server.py) checks `engine/stockfish/stockfish-linux-x86-64-universal` first (excluded from Git via `.gitignore` due to its 99 MB size) and automatically falls back to `stockfish` on your system `PATH`. Install Stockfish via your package manager if it isn't present locally:
> - **Linux (Ubuntu/Debian):** `sudo apt install stockfish`
> - **macOS:** `brew install stockfish`
> - **Windows:** Download Stockfish (or install via `winget` / Chocolatey) and add `stockfish` to your `PATH` (or place the binary in `engine/stockfish/`).

---

## 🚀 Startup Commands

*(With `.venv` activated, run all commands from the `Chess-Vision/` root directory. On Windows, use `python` instead of `python3` if `python3` is not aliased.)*

### 1. Web Studio (Recommended — Full UI + Stockfish Analysis)

Launches the FastAPI backend (`server.py`), loads `models/best3.pt` and Stockfish, serves the interactive analysis board at **`http://127.0.0.1:8000`**, and opens your browser automatically:

```bash
python3 app.py
```

For development with **auto-reload** on code changes:
```bash
python3 server.py
# or directly with uvicorn:
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

---

### 2. Standalone CV + FEN Pipeline (CLI & 3-Window OpenCV GUI)

Runs the full reconstruction pipeline (`main.py` / `image_to_fen.py`) on a single image, prints the detected pieces, ASCII board, and FEN in the terminal, saves `output/reconstructed_board.png`, and opens 3 interactive OpenCV windows:

```bash
python3 main.py test_images/image1.png
```

**Headless / No-GUI Mode** (prints terminal output and saves `output/reconstructed_board.png` without opening popup windows):
```bash
python3 main.py test_images/image1.png --no-popup
```

**Useful CLI Flags:**
| Flag | Default | Description |
|---|---|---|
| `image` | `image1.png` | Path to input image (checks `test_images/` automatically by filename) |
| `--model <path>` | `models/best3.pt` | Select weights (e.g. `models/best3.pt`, `models/best2.pt`, `models/custom.pt`) |
| `--conf <float>` | `0.15` | Detection confidence threshold |
| `--display-size <px>` | `640` | Popup & output image resolution (e.g. `640`, `832`) |
| `--imgsz <px>` | `416` | YOLO inference resolution (`416`, `640`, `800`) |
| `--calibrate` | `False` | Start directly in 4-corner click calibration mode |
| `--reset-corners` | `False` | Reset corners for this image to default calibration |
| `--no-augment` | `False` | Disable test-time augmentation (TTA) |
| `--no-multipass` | `False` | Disable multi-pass zoomed board crop fusion |
| `--no-popup` | `False` | Skip GUI windows (headless/batch mode) |

Example with custom model and inference size:
```bash
python3 main.py test_images/test4.png --model models/custom.pt --conf 0.25 --imgsz 640 --no-popup
```

---

## 🎯 Running Only the YOLOv8 Model (Raw Detections & Outputs)

If you want to run **only the object detection model** (without the FEN mapping, homography, OpenCV GUI, or web server) and inspect raw predictions and evaluation metrics:

### A. Quick Inference via Ultralytics `yolo` CLI

Run inference on a single image and save the annotated bounding-box image:
```bash
yolo predict model=models/best3.pt source=test_images/image1.png conf=0.15 imgsz=416 save=True
```

Run on all images in `test_images/` and also save raw `.txt` label + confidence files:
```bash
yolo predict model=models/best3.pt source=test_images/ conf=0.15 imgsz=416 save=True save_txt=True save_conf=True
```
- **Where outputs go:** Annotated images are saved under `runs/detect/predict/` (or `predict2/`, `predict3/`, ...), and `.txt` coordinates + confidences are saved in `runs/detect/predict*/labels/`.
- **Live preview window:** Add `show=True` to display the YOLO detection window immediately (when a desktop display is available).

### B. Python Snippet to Print Raw Boxes, Classes & Confidences

```bash
python3 -c "
from ultralytics import YOLO
model = YOLO('models/best3.pt')
results = model.predict('test_images/image1.png', conf=0.15, imgsz=416, save=True)
for box in results[0].boxes:
    cls_name = model.names[int(box.cls[0])]
    conf = float(box.conf[0])
    xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
    print(f'{cls_name:14s} conf={conf:.3f} box={xyxy}')
print('Saved annotated output to:', results[0].save_dir)
"
```

### C. Evaluate Model Accuracy (`yolo val`)

Run validation against labeled ground truth to inspect **Precision**, **Recall**, **mAP50**, **mAP50-95**, and generate confusion matrices / PR curves:

```bash
# Validate on the merged dataset:
yolo val model=models/best3.pt data=dataset/data.yaml imgsz=416

# Or validate custom.pt on the v2 dataset:
yolo val model=models/custom.pt data=v2/data.yaml imgsz=416
```
- **Where outputs go:** Terminal prints per-class and overall metrics; plots (`confusion_matrix.png`, `PR_curve.png`, `val_batch*_pred.jpg`, etc.) are saved in `runs/detect/val*/`.

---

## 🏋️‍♂️ Training & Fine-Tuning the Model

1. **Fine-tune on the merged dataset (`dataset/data.yaml`, 40 epochs, `imgsz=416`):**
   ```bash
   python3 train.py
   ```
   Saves the best checkpoint to `models/best3.pt` (and run artifacts to `runs/detect/finetune_v3_from_v1/`).

2. **Train on the custom home-board dataset (`v2/data.yaml`):**
   ```bash
   python3 customTrain.py --model yolov8n.pt --epochs 50 --imgsz 416 --batch 8
   ```
   Saves the best checkpoint to `models/custom.pt` (and run artifacts to `runs/detect/custom_v2/`).

---

## 🖥️ The 3 Popup Windows (Standalone GUI Mode)

When you run `python3 main.py <image>` (without `--no-popup`), 3 interactive windows open side-by-side:

| Window | Title | Description |
|---|---|---|
| **Window 1** | `1. Original Image` | Raw input photo with green corner dots. Corner picking occurs directly here when calibrating. |
| **Window 2** | `2. Detected Pieces` | YOLOv8 bounding boxes, piece labels, and red ground-contact base points. |
| **Window 3** | `3. 2D Chessboard Representation` | Clean digital 2D chessboard rendered with ranks 1–8 and files a–h. |

A side-by-side comparison of Window 2 and Window 3 is also saved automatically to `output/reconstructed_board.png`.

---

## ⌨️ Interactive Hotkeys (While Popups are Open)

- **`c`**: **In-Window Corner Calibration** — Click the 4 outer corners of the 8×8 playing squares directly on **Window 1**:
  1. Top-Left (`a1`)
  2. Top-Right (`a8`)
  3. Bottom-Right (`h8`)
  4. Bottom-Left (`h1`)
  *(Windows 2 and 3 recalculate automatically as soon as the 4th corner is clicked, and corners persist in `board_corners.json`.)*
- **`g`**: Toggle the 8×8 perspective grid overlay on/off.
- **`m`**: Toggle Multi-Pass Zoom detection on/off.
- **`i`**: Toggle YOLO inference resolution (`416` ↔ `640`).
- **`+` / `=`** and **`-` / `_`**: Increase or decrease popup display resolution (`416`–`1200` px).
- **`r`**: Reset corners to default calibration.
- **`q` or `ESC`**: Save final visual comparison and close the windows.

---

## 📋 Copying the FEN

The terminal prints a **clean FEN string** on its own dedicated line:
```text
CLEAN FEN (Ready to copy-paste into 365chess / Lichess / Chess.com):

  3k4/3p4/r4p2/2b3p1/1p2B3/1Q1rnP2/1P1PP1nN/R2K4 w - - 0 1
```

> [!NOTE]
> When importing into **365chess.com**, **Lichess**, or **Chess.com**, paste only the FEN string itself (e.g. `3k4/3p4/...`) without any extra words.
