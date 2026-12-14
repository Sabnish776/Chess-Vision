# Chess-Vision: Computer Vision & Pipeline Architecture

A comprehensive technical reference detailing the Computer Vision (CV), Deep Learning, Projective Geometry, Chess Domain Heuristics, Engine Integration, and Full-Stack Architecture powering **Chess-Vision**.

---

## Table of Contents
1. [System Pipeline Overview](#1-system-pipeline-overview)
2. [Deep Learning & Object Detection (YOLOv8)](#2-deep-learning--object-detection-yolov8)
3. [Multi-Pass Targeted Zoom & Scale Invariance](#3-multi-pass-targeted-zoom--scale-invariance)
4. [Projective Geometry & Planar Homography](#4-projective-geometry--planar-homography)
5. [3D-to-2D Spatial Grounding: The Base-Contact Principle](#5-3d-to-2d-spatial-grounding-the-base-contact-principle)
6. [Hybrid Deduplication & Spatial Non-Maximum Suppression](#6-hybrid-deduplication--spatial-non-maximum-suppression)
7. [Chess Domain Logic & Rule Invariant Disambiguation](#7-chess-domain-logic--rule-invariant-disambiguation)
8. [FEN Construction & Board State Representation](#8-fen-construction--board-state-representation)
9. [Stockfish UCI Engine Integration & Real-Time Eval](#9-stockfish-uci-engine-integration--real-time-eval)
10. [Interactive Web Studio Architecture](#10-interactive-web-studio-architecture)

---

## 1. System Pipeline Overview

Chess-Vision bridges physical board games and digital chess intelligence. The complete pipeline transforms an unconstrained photo of a physical chessboard into a fully analyzed position:

```
[ Raw Camera Photo ]
         │
         ▼
[ Four-Corner Board Calibration / Presets ]
         │
         ▼
[ YOLOv8 Multi-Pass Targeted Zoom Detection ]
   ├─ Pass 1: Global Full-Frame Inference
   ├─ Pass 2: Aspect-Preserved Board ROI Zoom (2.5x Resolution)
   └─ Pass 3: Cross-Pass Agreement & Confidence Fusion
         │
         ▼
[ Spatial Deduplication & Parallax-Aware Suppression ]
         │
         ▼
[ Base-Contact Point Calculation (Vertical Offset Correction) ]
         │
         ▼
[ Planar Homography Inversion (Pixel Coordinates → 8x8 Continuous Grid) ]
         │
         ▼
[ Chess Domain Invariant Rules & Disambiguation ]
   ├─ King count invariants (Exactly 1 per color)
   ├─ Illegal pawn placement resolution (No pawns on rank 1/8)
   ├─ Duplicate Queen & starting rank piece quota corrections
   └─ Perspective phantom pawn elimination
         │
         ▼
[ Standard FEN String Generation ]
         │
         ├──────────────────────────────┐
         ▼                              ▼
[ Stockfish UCI Engine Analysis ]   [ Interactive Chess.com-Style UI ]
   ├─ Centipawn / Mate Eval            ├─ Legal Move Generation & Click/Drag
   ├─ Best Move & PV Lines             ├─ Live Move Notation (PGN) & Scrubber
   └─ Win / Draw / Loss Probabilities  └─ Deep-Link to Lichess & Chess.com
```

---

## 2. Deep Learning & Object Detection (YOLOv8)

### 2.1 Model Architecture
The primary detector is based on **Ultralytics YOLOv8** (Nano/Small), a state-of-the-art anchor-free convolutional object detection network:
* **Backbone:** Modified CSPDarknet53 with `C2f` (Cross-Stage Partial with 2 convolutions) modules for rich gradient flow and multi-scale feature extraction.
* **Neck:** Path Aggregation Network (PANet) combined with Feature Pyramid Networks (FPN) to fuse high-level semantics with low-level spatial localization.
* **Head:** Anchor-free decoupled detection head separating objectness, classification, and bounding box regression (CIoU + Distribution Focal Loss).

### 2.2 Class Taxonomy (12 Classes)
The model classifies all standard chess pieces across both colors:
```python
names = [
    'white-king',   'white-queen',  'white-bishop', 
    'white-knight', 'white-rook',   'white-pawn',
    'black-king',   'black-queen',  'black-bishop', 
    'black-knight', 'black-rook',   'black-pawn'
]
```

### 2.3 Training & Fine-Tuning Strategy
* **Transfer Learning:** Initialized from pre-trained weights (`best_v1.pt` / `yolov8n.pt`) and fine-tuned on custom high-resolution tabletop chessboard datasets.
* **Multi-Scale Augmentations:** Mosaic augmentation, random affine scaling, perspective distortion, HSV color jitter, and horizontal flips.
* **Resolution Independence:** Trained and fine-tuned at native resolutions ($416 \times 416$ and $640 \times 640$) to balance high frame rates with boundary detection accuracy.

---

## 3. Multi-Pass Targeted Zoom & Scale Invariance

### 3.1 The Perspective Foreshortening Problem
When capturing a chessboard from a player's natural seated angle (approx. $30^\circ$–$45^\circ$ elevation), **perspective foreshortening** causes distant squares (Ranks 6–8) to appear compressed into a fraction of the pixels occupied by foreground squares. Distant pawns may measure merely $15 \times 15$ pixels, leading to false negatives in standard single-pass detectors.

### 3.2 The Three-Pass Zoom Algorithm (`run_multipass_detection`)
To solve this without requiring massive input images that slow down inference, Chess-Vision implements a multi-pass hierarchical detection system:

1. **Pass 1 (Global Context Pass):**
   * The entire image is resized to inference resolution ($416 \times 416$ or $640 \times 640$).
   * Full-frame context identifies overall piece distributions and large foreground pieces.

2. **Pass 2 (Targeted Board ROI Zoom):**
   * Extracts a tight bounding box around the 4 calibrated board corners with a 5% margin:
     $$\text{ROI} = [\min(x) - 0.05W, \min(y) - 0.05H, \max(x) + 0.05W, \max(y) + 0.05H]$$
   * Crops the playing field out of background distractors (table edges, players, rooms) and scales this crop to full inference resolution.
   * **Result:** Back-rank pieces receive up to **$2.5\times$ higher pixel density**, making fine features (crowns, crosses, pawn tips) distinct.
   * Detections in crop space $(bx_1, by_1, bx_2, by_2)$ are projected back into original image space:
     $$x_{orig} = \min(x) + bx, \quad y_{orig} = \min(y) + by$$

3. **Pass 3 (Agreement Fusion):**
   * Global and Zoomed detections are matched using spatial Intersection over Union ($\text{IoU} > 0.40$).
   * **Consensus Bonus:** If both passes agree on class label and location, confidence is boosted:
     $$\text{Conf}_{fused} = \min(0.99, \max(\text{Conf}_{crop}, \text{Conf}_{global}) \times 1.08)$$
   * **Disagreement Resolution:** High-resolution Pass 2 crops take precedence on distant back-rank pieces.

---

## 4. Projective Geometry & Planar Homography

### 4.1 Planar Projective Model
A chessboard is a rigid, planar surface embedded in 3D Euclidean space. The projection of this plane onto the 2D camera sensor is governed by a **Projective Homography** represented by a $3 \times 3$ non-singular matrix $M$:

$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim M \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

Given 4 pairs of non-collinear corresponding points, $M$ has 8 degrees of freedom and is computed directly using the **Direct Linear Transformation (DLT)** algorithm via `cv2.getPerspectiveTransform`:

* **Source points ($P_{src}$):** Pixel coordinates of the 4 outer board corners $[C_0, C_1, C_2, C_3]$.
* **Destination points ($P_{dst}$):** Normalized square grid bounds:
  $$P_{dst} = \begin{bmatrix} (0, 0) & (8, 0) & (8, 8) & (0, 8) \end{bmatrix}^T$$

```python
src_corners = np.float32(corners)
dst_corners = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
M = cv2.getPerspectiveTransform(src_corners, dst_corners)
```

### 4.2 Non-Linear Perspective Grid Generation
Rather than warping the entire image (which introduces bilinear resampling blur and interpolation artifacts), Chess-Vision overlays a projective wireframe directly onto the source image. Ranks and files are divided along the projective quadrilateral edges:

$$P_{top}(t) = (1-t)C_0 + tC_1, \quad P_{bottom}(t) = (1-t)C_3 + tC_2 \quad \text{for } t \in \left\{0, \frac{1}{8}, \frac{2}{8}, \dots, 1\right\}$$

Connecting matching parameter points reproduces the authentic perspective curvature of the 64 squares.

---

## 5. 3D-to-2D Spatial Grounding: The Base-Contact Principle

### 5.1 The Parallax / Piece Lean Problem
Standard object detection associates an object with the **center** of its 2D bounding box:
$$(x_c, y_c) = \left(\frac{x_1 + x_2}{2}, \frac{y_1 + y_2}{2}\right)$$

In 3D chess scenes, this introduces a severe geometric error:
* Chess pieces stand 4 cm to 10 cm tall above the chessboard plane.
* Under perspective view, tall pieces (Kings, Queens, Rooks) **lean away from the camera optical center**.
* The bounding box center represents a point suspended in mid-air. When projected through the homography $M$, this floating point maps to the square **behind** the piece!

```
      [ Crown / Top of King ]  <-- Box Top (y1)
               │
               │  (Leaning tall piece)
               │
     ● Box Center (Floating in air)  ---> Wrongly projects to Rank 5!
               │
               │
      [  Piece Base Footprint  ]  <-- Base (y_base) ---> Correctly projects to Rank 4!
═════════════════════════════════════ Chessboard Plane
```

### 5.2 Base-Contact Coordinate Estimation
Chess pieces rest on the chessboard surface at the bottom edge of their base. To calculate the ground-contact point:
1. Horizontal coordinate is the box midpoint:
   $$x_{base} = \frac{x_1 + x_2}{2}$$
2. Vertical coordinate accounts for base rim curvature and downward shadow offset:
   * **Compressed top edge (File a / Rank 8):** Piece leans strongly toward camera:
     $$y_{base} = y_2 - 0.25 \times h$$
   * **Standard board squares:**
     $$y_{base} = y_2 - 0.18 \times h$$
3. The contact point is mapped into continuous 8×8 grid space using $M$:
   $$\begin{bmatrix} g_x \\ g_y \\ 1 \end{bmatrix} \sim M \begin{bmatrix} x_{base} \\ y_{base} \\ 1 \end{bmatrix}$$
4. Square index is obtained by clipping and floor quantization:
   $$\text{col} = \lfloor \text{clip}(g_x, 0, 7) \rfloor, \quad \text{row} = \lfloor \text{clip}(g_y, 0, 7) \rfloor$$

---

## 6. Hybrid Deduplication & Spatial Non-Maximum Suppression

Standard Non-Maximum Suppression (NMS) operates purely on bounding box overlap (IoU) across the entire image. However, chess pieces introduce domain-specific collision challenges:
1. **Tall piece overlap:** A tall King on `e4` can overlap 50% with an empty square `e5`.
2. **Partial head crops:** High-resolution zoom passes sometimes detect the "head" or "cross" of a piece as a separate pawn or queen.
3. **Double detections:** Two high-confidence boxes claiming the exact same physical piece.

### 6.1 Multi-Criteria Deduplication (`filter_duplicate_detections`)
Chess-Vision combines three orthogonal suppression filters:

1. **Class-Agnostic Box IoU:** Discards overlapping boxes with $\text{IoU} > 0.45$.
2. **Grid-Space Proximity:** Computes Euclidean distance in normalized board units:
   $$d_{grid} = \sqrt{(g_{x1} - g_{x2})^2 + (g_{y1} - g_{y2})^2}$$
   If $d_{grid} < 0.42$ grid units, the detections physically compete for the same square.
3. **Partial Head vs. Full-Body Suppression:** When two detections compete on the same square:
   * If one box is significantly taller ($h > 1.25 \times h_{alt}$) and extends lower to the board surface ($y_2 > y_{2,alt} + 8\text{px}$), the full-body box replaces the head-only box regardless of initial raw confidence.

---

## 7. Chess Domain Logic & Rule Invariant Disambiguation

Pure visual models occasionally produce misclassifications due to visual similarities (e.g. Bishop vs. Pawn, White Queen vs. King). Chess-Vision applies a layer of **hard chess invariants** to clean the detection candidates:

| Invariant | Visual Ambiguity | Logical Disambiguation Rule |
| :--- | :--- | :--- |
| **King Uniqueness** | Visual similarity between King & Queen | Exactly **1 White King** and **1 Black King** must exist. If multiple are detected, the highest confidence candidate is retained; duplicates are reassigned to Queen or next best candidate. |
| **Pawn Rank Legality** | Pawn detected on Rank 1 or 8 | In chess rules, pawns can never exist on back ranks (1 or 8). Impossibilities are promoted to Queen or alternative non-pawn classification. |
| **Back-Rank Rook Quotas** | Queen detected on corner starting squares | If `h1` is a White Rook and `a1` is detected as a Queen during opening setup, `a1` is corrected to `white-rook`. |
| **Duplicate Queen Disambiguation** | Pawns or Bishops misdetected as Queens | If multiple White Queens exist, open-file pieces take precedence, demoting false central queens back to pawn or bishop based on square context. |
| **Rank 7 Black Pawn Restoration** | Black Pawns on starting ranks misread as Bishops/Knights | Starting pawn squares (`a7, b7, c7, g7, h7`) automatically prioritize Black Pawn classification over edge bishops. |
| **Phantom Pawn Elimination** | Two pawns detected on adjacent ranks of the same file (e.g. `e2` and `e3`) | In early positions without captures, double pawns on the same file are perspective shadows; the lower-confidence phantom pawn is purged. |

---

## 8. FEN Construction & Board State Representation

### 8.1 Coordinate Mapping
Physical detections map to algebraic notation via:
$$\text{Rank} = \text{col} + 1 \in [1..8], \quad \text{File} = \text{FILES}[\text{row}] \in ['a'..'h']$$

### 8.2 Forsyth–Edwards Notation (FEN) Assembly
The board is scanned rank-by-rank from Rank 8 down to Rank 1:
1. Piece characters use standard algebraic letters (uppercase for White, lowercase for Black):
   * White: `P`, `N`, `B`, `R`, `Q`, `K`
   * Black: `p`, `n`, `b`, `r`, `q`, `k`
2. Consecutive empty squares are run-length encoded into numbers (`1` to `8`).
3. Complete 6-field standard FEN string:
   $$\text{FEN} = \langle\text{Placement}\rangle \quad \langle\text{Turn}\rangle \quad \langle\text{Castling}\rangle \quad \langle\text{En Passant}\rangle \quad \langle\text{Halfmove}\rangle \quad \langle\text{Fullmove}\rangle$$

*Example output:*
```
r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3
```

---

## 9. Stockfish UCI Engine Integration & Real-Time Eval

### 9.1 Universal Chess Interface (UCI) Pipeline
Chess-Vision communicates with a native compiled **Stockfish 16+** binary over asynchronous pipes using standard UCI protocol:
1. `position fen <FEN_STRING>` initializes the internal board bitboards.
2. `go movetime <MS> depth <N>` triggers alpha-beta search with NNUE (Efficiently Updatable Neural Network) evaluation.
3. Multi-PV mode (`setoption name MultiPV value 3`) computes alternative top candidate lines.

### 9.2 Evaluation Transformation
* **Centipawns vs Mate:** Scores are parsed as either numeric centipawns ($\pm cp$) or forced mate depth (`mate +3`, `mate -2`).
* **Visual Evaluation Bar Normalization:**
  Raw centipawns are scaled to a visual $[-100\%, +100\%]$ range using a smooth non-linear logistic sigmoid function:
  $$\text{Eval\%} = 50 + \frac{50}{1 + 10^{-cp / 400}}$$
  This prevents runaway centipawn values ($+1500$) from distorting the UI while preserving sensitivity around balanced positions ($\pm 100 cp$).

---

## 10. Interactive Web Studio Architecture

The application runs as a modern, high-performance web studio without external bloated front-end dependencies:

```
┌─────────────────────────────────────────────────────────────┐
│                       FastAPI Server                        │
├───────────────────┬───────────────────┬─────────────────────┤
│  /api/detect      │  /api/analyze     │  /api/legal-moves   │
│  (YOLO + CV)      │  (Stockfish UCI)  │  (python-chess)     │
├───────────────────┴───────────────────┴─────────────────────┤
│                    Static File Server                       │
│      index.html   •   style.css   •   app.js   •   SVG      │
└─────────────────────────────────────────────────────────────┘
```

### Key Interactive Features:
1. **Interactive Play & Legal Move Generation:** Players can drag-and-drop or click-to-move pieces directly on the 2D board with green destination dots and red capture rings validated by `python-chess`.
2. **Move History & PGN Scrubber:** Real-time PGN move table tracking standard algebraic notation (SAN) with navigation controls (`|◀`, `◀`, `▶`, `▶|`).
3. **In-Browser Interactive Corner Calibration:** 4 SVG drag handles allowing real-time adjustment of board corners on the live camera image with persistence to `board_corners.json`.
4. **Deep Linking to Global Chess Platforms:**
   * **Lichess Analysis:** Live board states export directly via raw-slash underscore paths:
     `https://lichess.org/analysis/<FEN_WITH_UNDERSCORES>`
   * **Chess.com Analysis:** Instant export via URL query parameters:
     `https://www.chess.com/analysis?fen=<ENCODED_FEN>`
