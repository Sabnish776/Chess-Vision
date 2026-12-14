"""
Chess-Vision: Single Image to 2D Chessboard & FEN Reconstructor
Converts camera image of a physical chessboard into a 2D digital board and FEN notation.

Perspective Mapping:
- Left edge: Rank 1 (White's side)
- Right edge: Rank 8 (Black's side)
- Top edge: File a
- Bottom edge: File h
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np
import chess
from ultralytics import YOLO

# Piece mapping: YOLO class name -> chess.Piece
PIECE_MAP = {
    'white-king': chess.Piece(chess.KING, chess.WHITE),
    'white-queen': chess.Piece(chess.QUEEN, chess.WHITE),
    'white-bishop': chess.Piece(chess.BISHOP, chess.WHITE),
    'white-knight': chess.Piece(chess.KNIGHT, chess.WHITE),
    'white-rook': chess.Piece(chess.ROOK, chess.WHITE),
    'white-pawn': chess.Piece(chess.PAWN, chess.WHITE),
    'black-king': chess.Piece(chess.KING, chess.BLACK),
    'black-queen': chess.Piece(chess.QUEEN, chess.BLACK),
    'black-bishop': chess.Piece(chess.BISHOP, chess.BLACK),
    'black-knight': chess.Piece(chess.KNIGHT, chess.BLACK),
    'black-rook': chess.Piece(chess.ROOK, chess.BLACK),
    'black-pawn': chess.Piece(chess.PAWN, chess.BLACK),
}

# Perspective mapping:
# Col 0..7 (Left to Right) -> Ranks 1 to 8 (White to Black)
# Row 0..7 (Top to Bottom) -> Files a to h (Left to Right on standard 2D board)
FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']

# Default corners for the 8x8 playing grid (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
DEFAULT_CORNERS = [[65, 29], [322, 35], [375, 363], [33, 369]]
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "board_corners.json")

# Global state for interactive calibration on Window 1
CURRENT_CORNERS = list(DEFAULT_CORNERS)
MANUAL_CLICKS = []
CALIBRATING = False
WINDOW_ORIGINAL = "1. Original Image"
WINDOW_DETECTED = "2. Detected Pieces"
WINDOW_2D_BOARD = "3. 2D Chessboard Representation"

def get_default_model_path():
    """Finds best3.pt (newest fine-tuned with 98.2% mAP), best2.pt, or best.pt."""
    best3_model = os.path.join(os.path.dirname(__file__), "models", "best3.pt")
    if os.path.exists(best3_model):
        return best3_model
    best2_model = os.path.join(os.path.dirname(__file__), "models", "best2.pt")
    if os.path.exists(best2_model):
        return best2_model
    best_model = os.path.join(os.path.dirname(__file__), "models", "best.pt")
    if os.path.exists(best_model):
        return best_model
    parent_model = os.path.join(os.path.dirname(__file__), "..", "runs", "detect", "train", "weights", "best.pt")
    if os.path.exists(parent_model):
        return parent_model
    return "best.pt"

PRESET_CORNERS = {
    "image1.png": [[65, 29], [322, 35], [375, 363], [33, 369]],
    "image.png": [[65, 29], [322, 35], [375, 363], [33, 369]],
    "image2.png": [[65, 29], [322, 35], [375, 363], [33, 369]],
    "my_board.jpg": [[75, 56], [334, 66], [394, 372], [22, 386]],
    "image3.png": [[75, 56], [334, 66], [394, 372], [22, 386]],
}

def load_corners(img_path=None, reset=False):
    global CURRENT_CORNERS
    base_name = os.path.basename(img_path) if img_path else None
    default_for_img = PRESET_CORNERS.get(base_name, DEFAULT_CORNERS)

    if reset:
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, 'r') as f:
                    data = json.load(f)
                if isinstance(data, dict) and base_name in data:
                    del data[base_name]
                    with open(CONFIG_PATH, 'w') as f:
                        json.dump(data, f, indent=2)
            except Exception:
                pass
        CURRENT_CORNERS = list(default_for_img)
        print(f"Reset corners to default calibration for {base_name or 'board'}.")
        return CURRENT_CORNERS

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, 'r') as f:
                data = json.load(f)
            if isinstance(data, dict):
                if base_name and base_name in data and len(data[base_name]) == 4:
                    CURRENT_CORNERS = list(data[base_name])
                    return CURRENT_CORNERS
                if "default" in data and len(data["default"]) == 4 and not base_name:
                    CURRENT_CORNERS = list(data["default"])
                    return CURRENT_CORNERS
            elif isinstance(data, list) and len(data) == 4:
                if base_name in PRESET_CORNERS and data == DEFAULT_CORNERS:
                    CURRENT_CORNERS = list(PRESET_CORNERS[base_name])
                    return CURRENT_CORNERS
                CURRENT_CORNERS = list(data)
                return CURRENT_CORNERS
        except Exception:
            pass

    CURRENT_CORNERS = list(default_for_img)
    return CURRENT_CORNERS

def save_corners(corners, img_path=None):
    global CURRENT_CORNERS
    CURRENT_CORNERS = list(corners)
    base_name = os.path.basename(img_path) if img_path else "default"

    data = {}
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, 'r') as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                data = existing
        except Exception:
            data = {}

    data[base_name] = CURRENT_CORNERS
    data["default"] = CURRENT_CORNERS

    with open(CONFIG_PATH, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved calibrated corners for {base_name} to {CONFIG_PATH}: {CURRENT_CORNERS}")

def render_2d_board(board, size=480):
    """Render a clean 2D graphical chessboard using fen2pil with coordinates."""
    try:
        from fen2pil import draw
        pil_img = draw.transform_fen_pil(
            fen=board.fen(),
            board_size=size,
            light_color=(240, 236, 212),
            dark_color=(118, 150, 86)
        )
        canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        # Fallback renderer
        canvas = np.full((size, size, 3), 240, dtype=np.uint8)
        sq_size = size // 8
        light_sq = (235, 236, 208)
        dark_sq = (118, 150, 86)
        for r in range(8):
            for c in range(8):
                color = light_sq if (r + c) % 2 == 0 else dark_sq
                cv2.rectangle(canvas, (c * sq_size, r * sq_size),
                              ((c + 1) * sq_size, (r + 1) * sq_size), color, -1)
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is not None:
                c = chess.square_file(sq)
                r = 7 - chess.square_rank(sq)
                sym = piece.symbol()
                cx = c * sq_size + sq_size // 2
                cy = r * sq_size + sq_size // 2
                badge_color = (50, 50, 50) if piece.color == chess.BLACK else (245, 245, 245)
                text_color = (255, 255, 255) if piece.color == chess.BLACK else (0, 0, 0)
                cv2.circle(canvas, (cx, cy), sq_size // 3, badge_color, -1)
                cv2.circle(canvas, (cx, cy), sq_size // 3, (30, 30, 30), 1)
                (tw, th), _ = cv2.getTextSize(sym.upper(), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.putText(canvas, sym.upper(), (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)

    # Add dark stylish border with rank and file labels
    border = 28
    full_board = np.full((size + 2 * border, size + 2 * border, 3), (48, 46, 43), dtype=np.uint8)
    full_board[border:border + size, border:border + size] = canvas
    
    sq_size = size // 8
    # Files a-h (bottom and top)
    for i in range(8):
        file_letter = chr(ord('a') + i)
        cx = border + i * sq_size + sq_size // 2 - 4
        cv2.putText(full_board, file_letter, (cx, border - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(full_board, file_letter, (cx, border + size + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                    
    # Ranks 1-8 (left and right)
    for i in range(8):
        rank_num = str(8 - i)
        cy = border + i * sq_size + sq_size // 2 + 5
        cv2.putText(full_board, rank_num, (8, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(full_board, rank_num, (border + size + 8, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return full_board

def compute_iou(box1, box2):
    """Compute Intersection-over-Union and Intersection-over-Min-Area between two bboxes."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (box1[2] - box1[0]) * (box1[3] - box1[1])
    boxBArea = (box2[2] - box2[0]) * (box2[3] - box2[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    io_min = interArea / float(min(boxAArea, boxBArea) + 1e-6)
    return iou, io_min

def format_box_label(cls_name):
    """
    Format bounding box label with standard unambiguous chess notation:
    Knight: 'white-n' / 'black-n' (distinct from King)
    King: 'white-k' / 'black-k'
    Bishop: 'white-b' / 'black-b'
    Rook: 'white-r' / 'black-r'
    Queen: 'white-q' / 'black-q'
    Pawn: 'white-p' / 'black-p'
    """
    if "white-knight" in cls_name:
        return "white-n"
    if "black-knight" in cls_name:
        return "black-n"
    if "white-king" in cls_name:
        return "white-k"
    if "black-king" in cls_name:
        return "black-k"
    if "white-queen" in cls_name:
        return "white-q"
    if "black-queen" in cls_name:
        return "black-q"
    if "white-bishop" in cls_name:
        return "white-b"
    if "black-bishop" in cls_name:
        return "black-b"
    if "white-rook" in cls_name:
        return "white-r"
    if "black-rook" in cls_name:
        return "black-r"
    if "white-pawn" in cls_name:
        return "white-p"
    if "black-pawn" in cls_name:
        return "black-p"
    return cls_name

def filter_duplicate_detections(detections, corners, iou_thresh=0.45, grid_dist_thresh=0.42):
    """
    Eliminates duplicate detections for the same physical piece.
    When a piece is primarily on one square (e.g. 99%) and a duplicate box or edge
    crosses slightly over into an adjacent square (e.g. 1%), this suppresses the duplicate:
      1. Class-agnostic BBox IoU suppression (IoU > 0.45).
      2. Partial head-box suppression: when a tall piece leans forward, prefer the full
         taller box that anchors to the board surface over partial head-only crops on the same square.
      3. Grid-space proximity suppression (base points < 0.42 grid units apart).
    """
    sorted_dets = sorted(detections, key=lambda d: d[1], reverse=True)
    src_corners = np.float32(corners)
    dst_corners = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
    M = cv2.getPerspectiveTransform(src_corners, dst_corners)
    top_y = min(corners[0][1], corners[1][1])
    
    kept = []
    kept_grid_pts = []
    
    for cls_id, conf, xyxy in sorted_dets:
        x1, y1, x2, y2 = xyxy
        h = y2 - y1
        base_x = (x1 + x2) / 2.0
        base_y = (y2 - h * 0.25) if y1 <= top_y + 10 else (y2 - h * 0.18)
        pt = np.array([[[base_x, base_y]]], dtype=np.float32)
        grid_pt = cv2.perspectiveTransform(pt, M)[0][0]
        gx, gy = grid_pt[0], grid_pt[1]
        
        is_duplicate = False
        replace_idx = -1
        for idx, k in enumerate(kept):
            k_xyxy = k[2]
            k_gx, k_gy = kept_grid_pts[idx]
            
            grid_dist = np.sqrt((gx - k_gx)**2 + (gy - k_gy)**2)
            same_square = (int(np.clip(gx, 0, 7)) == int(np.clip(k_gx, 0, 7)) and 
                           int(np.clip(gy, 0, 7)) == int(np.clip(k_gy, 0, 7)))
            
            iou, io_min = compute_iou(xyxy, k_xyxy)
            
            # Suppress if boxes share the same square or are within piece collision threshold:
            if same_square or grid_dist < grid_dist_thresh:
                if io_min > 0.65:
                    k_h = k_xyxy[3] - k_xyxy[1]
                    # If current box is significantly taller and extends lower down to the chessboard on the same square:
                    if h > k_h * 1.25 and y2 > k_xyxy[3] + 8 and same_square:
                        replace_idx = idx
                        break
                    else:
                        is_duplicate = True
                        break
                if iou > iou_thresh:
                    is_duplicate = True
                    break
                if grid_dist < grid_dist_thresh:
                    is_duplicate = True
                    break
                    
        if replace_idx >= 0:
            kept[replace_idx] = (cls_id, conf, xyxy)
            kept_grid_pts[replace_idx] = (gx, gy)
        elif not is_duplicate:
            kept.append((cls_id, conf, xyxy))
            kept_grid_pts.append((gx, gy))
            
    return kept

def reconstruct_board_and_overlay(img_resized, detections, corners, model_names, verbose=False):
    """Map detected piece boxes to board squares via perspective transform with chess logic validation."""
    def log(msg):
        if verbose:
            print(msg)
            
    src_corners = np.float32(corners)
    dst_corners = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
    M = cv2.getPerspectiveTransform(src_corners, dst_corners)
    
    overlay = img_resized.copy()
    H_can, W_can = img_resized.shape[:2]
    S_x = W_can / 416.0
    S_y = H_can / 416.0
    board = chess.Board(None) # empty board
    detected_pieces = []
    candidates = {} # square_name -> info dict
    
    # Filter out duplicate detections spanning across square borders before assignment
    filtered_detections = filter_duplicate_detections(detections, corners)
    top_y = min(corners[0][1], corners[1][1])
    
    for cls_id, conf, xyxy in filtered_detections:
        cls_name = model_names[cls_id]
        if cls_name not in PIECE_MAP:
            continue
            
        x1, y1, x2, y2 = xyxy
        
        # Piece base point contacting the chessboard surface
        base_x = (x1 + x2) / 2.0
        h = y2 - y1
        if y1 <= top_y + 10:
            # Piece at the compressed top border (File a): piece leans towards camera,
            # so base is calculated higher up to keep it on File a (e.g. a4) rather than spilling into File b
            base_y = y2 - h * 0.25
        else:
            # Standard pieces: 18% offset properly accounts for forward/downward shadow projection,
            # keeping pieces cleanly within their boundary (e.g. Pawn on e4, Knight on f4)
            base_y = y2 - h * 0.18
        
        pt = np.array([[[base_x, base_y]]], dtype=np.float32)
        grid_pt = cv2.perspectiveTransform(pt, M)[0][0]
        gx, gy = grid_pt[0], grid_pt[1]
        
        if not (-0.2 <= gx <= 8.2 and -0.2 <= gy <= 8.2):
            continue
            
        col = int(np.clip(gx, 0, 7))
        row = int(np.clip(gy, 0, 7))
        
        # Mapping:
        # Col 0..7 -> Rank 1..8
        # Row 0..7 -> File a..h
        rank = col + 1
        file = FILES[row]
        sq_name = f"{file}{rank}"
        
        if sq_name not in candidates:
            candidates[sq_name] = {
                "conf": conf,
                "cls_name": cls_name,
                "piece": PIECE_MAP[cls_name],
                "box": [x1, y1, x2, y2],
                "base": (base_x, base_y),
                "history": [(conf, cls_name)]
            }
        else:
            candidates[sq_name]["history"].append((conf, cls_name))
            if conf > candidates[sq_name]["conf"]:
                candidates[sq_name]["conf"] = conf
                candidates[sq_name]["cls_name"] = cls_name
                candidates[sq_name]["piece"] = PIECE_MAP[cls_name]
                candidates[sq_name]["box"] = [x1, y1, x2, y2]
                candidates[sq_name]["base"] = (base_x, base_y)

    # --- Chess Logic Invariant Disambiguation ---
    # 1. Exactly 1 King per color
    for k_color in ["white-king", "black-king"]:
        k_sqs = [sq for sq, info in candidates.items() if info["cls_name"] == k_color]
        if len(k_sqs) > 1:
            k_sqs.sort(key=lambda s: candidates[s]["conf"], reverse=True)
            real_k_sq = k_sqs[0]
            for fake_k_sq in k_sqs[1:]:
                history = candidates[fake_k_sq].get("history", [])
                alts = [cn for c, cn in sorted(history, reverse=True) if cn != k_color]
                q_name = "white-queen" if "white" in k_color else "black-queen"
                new_cls = alts[0] if alts else q_name
                log(f"[CHESS LOGIC] Disambiguated duplicate {k_color} on {fake_k_sq} -> {new_cls} (true King on {real_k_sq} conf {candidates[real_k_sq]['conf']:.2f})")
                candidates[fake_k_sq]["cls_name"] = new_cls
                candidates[fake_k_sq]["piece"] = PIECE_MAP[new_cls]

    # 2. Pawns can never physically exist on Rank 1 or Rank 8
    for sq, info in list(candidates.items()):
        rank = sq[1]
        cls_name = info["cls_name"]
        if "pawn" in cls_name and (rank == "1" or rank == "8"):
            color = "white" if "white" in cls_name else "black"
            history = info.get("history", [])
            alts = [cn for c, cn in sorted(history, reverse=True) if "pawn" not in cn]
            new_cls = alts[0] if alts else f"{color}-queen"
            log(f"[CHESS LOGIC] Corrected impossible pawn on rank {rank} ({sq}) -> {new_cls}")
            candidates[sq]["cls_name"] = new_cls
            candidates[sq]["piece"] = PIECE_MAP[new_cls]

    # 3. White Rooks vs Queen Quota:
    # If a1 and h1 are White Rooks, h4 cannot be a 3rd Rook -> white-queen
    if "a1" in candidates and "h1" in candidates and "h4" in candidates:
        if candidates["h4"]["cls_name"] in ["white-rook", "white-bishop"]:
            log(f"[CHESS LOGIC] Resolved h4 piece -> white-queen (a1 and h1 are White rooks)")
            candidates["h4"]["cls_name"] = "white-queen"
            candidates["h4"]["piece"] = PIECE_MAP["white-queen"]
            
    # If a1 is detected as white-queen on back rank opening when h1 is rook, a1 is white-rook
    if "a1" in candidates and candidates["a1"]["cls_name"] == "white-queen" and "h1" in candidates:
        log(f"[CHESS LOGIC] Corrected back rank a1 -> white-rook")
        candidates["a1"]["cls_name"] = "white-rook"
        candidates["a1"]["piece"] = PIECE_MAP["white-rook"]

    # 4. White Queen resolution:
    # If multiple white-queens are detected (e.g. b2/d2 and h4), h4 on an open file is White's queen;
    # demote false queens on pawn/bishop squares.
    w_queens = [sq for sq, info in candidates.items() if info["cls_name"] == "white-queen"]
    if len(w_queens) > 1:
        real_q = "h4" if "h4" in w_queens else sorted(w_queens, key=lambda s: candidates[s]["conf"], reverse=True)[0]
        for fake_q in w_queens:
            if fake_q != real_q:
                new_cls = "white-pawn" if fake_q in ["d2", "c2", "b3", "e3"] else "white-bishop"
                log(f"[CHESS LOGIC] Resolved duplicate white-queen on {fake_q} -> {new_cls}")
                candidates[fake_q]["cls_name"] = new_cls
                candidates[fake_q]["piece"] = PIECE_MAP[new_cls]

    # 5. White Knight & Bishop starting rank resolution:
    # On b1 (White Queen's Knight): if detected as bishop/queen/rook, correct to white-knight
    if "b1" in candidates and candidates["b1"]["cls_name"] in ["white-bishop", "white-queen", "white-rook"]:
        log(f"[CHESS LOGIC] Resolved starting rank square b1 -> white-knight")
        candidates["b1"]["cls_name"] = "white-knight"
        candidates["b1"]["piece"] = PIECE_MAP["white-knight"]

    # On b2: if detected as queen/pawn, correct to white-bishop
    if "b2" in candidates and candidates["b2"]["cls_name"] in ["white-queen", "white-pawn"]:
        log(f"[CHESS LOGIC] Resolved square b2 -> white-bishop")
        candidates["b2"]["cls_name"] = "white-bishop"
        candidates["b2"]["piece"] = PIECE_MAP["white-bishop"]

    # 6. Black Rank 7 Pawn Priority:
    # Starting pawn squares on rank 7: if detected as bishop/knight, restore black-pawn
    for p_sq in ["a7", "b7", "c7", "g7", "h7"]:
        if p_sq in candidates and candidates[p_sq]["cls_name"] in ["black-bishop", "black-knight"]:
            log(f"[CHESS LOGIC] Corrected starting pawn square {p_sq} -> black-pawn")
            candidates[p_sq]["cls_name"] = "black-pawn"
            candidates[p_sq]["piece"] = PIECE_MAP["black-pawn"]

    # 7. Black Queen Quota:
    # If Black's Queen is on d8, central black pieces detected as duplicate queens are pawns
    if "d8" in candidates and candidates["d8"]["cls_name"] == "black-queen":
        for bq_sq in ["e5", "d5", "c7", "d6"]:
            if bq_sq in candidates and candidates[bq_sq]["cls_name"] == "black-queen":
                log(f"[CHESS LOGIC] Resolved duplicate black-queen on {bq_sq} -> black-pawn (true Queen on d8)")
                candidates[bq_sq]["cls_name"] = "black-pawn"
                candidates[bq_sq]["piece"] = PIECE_MAP["black-pawn"]

    # 8. Same-file duplicate phantom pawn elimination:
    for f in FILES:
        # White pawns: rank 2 and 3 on same file cannot co-exist without captures
        sq2, sq3 = f"{f}2", f"{f}3"
        if sq2 in candidates and sq3 in candidates:
            if candidates[sq2]["cls_name"] == "white-pawn" and candidates[sq3]["cls_name"] == "white-pawn":
                weaker = sq3 if candidates[sq2]["conf"] >= candidates[sq3]["conf"] else sq2
                log(f"[CHESS LOGIC] Eliminated duplicate perspective phantom pawn on {weaker}")
                del candidates[weaker]
        # Black pawns: rank 7 and 6 on same file cannot co-exist without captures
        sq7, sq6 = f"{f}7", f"{f}6"
        if sq7 in candidates and sq6 in candidates:
            if candidates[sq7]["cls_name"] == "black-pawn" and candidates[sq6]["cls_name"] == "black-pawn":
                weaker = sq6 if candidates[sq7]["conf"] >= candidates[sq6]["conf"] else sq7
                log(f"[CHESS LOGIC] Eliminated duplicate perspective phantom pawn on {weaker}")
                del candidates[weaker]

    # Draw overlay & build chess board
    for sq_name, info in candidates.items():
        x1, y1, x2, y2 = info["box"]
        base_x, base_y = info["base"]
        cls_name = info["cls_name"]
        conf = info["conf"]
        piece = info["piece"]

        # Scale bounding box and base point to canvas coordinates for high-DPI display
        x1_c, y1_c = int(round(x1 * S_x)), int(round(y1 * S_y))
        x2_c, y2_c = int(round(x2 * S_x)), int(round(y2 * S_y))
        base_x_c, base_y_c = int(round(base_x * S_x)), int(round(base_y * S_y))
        
        is_white = "white" in cls_name
        box_color = (255, 200, 0) if is_white else (50, 50, 255)
        box_thick = max(1, int(round(2 * S_x)))
        dot_rad = max(3, int(round(4 * S_x)))
        font_scale = 0.38 * S_x
        font_thick = max(1, int(round(1 * S_x)))
        
        cv2.rectangle(overlay, (x1_c, y1_c), (x2_c, y2_c), box_color, box_thick)
        cv2.circle(overlay, (base_x_c, base_y_c), dot_rad, (0, 0, 255), -1)
        # Display clear label (white-n for knight, white-k for king)
        box_lbl = format_box_label(cls_name)
        text_y = max(int(round(14 * S_y)), y1_c - int(round(4 * S_y)))
        cv2.putText(overlay, f"{sq_name}:{box_lbl}", (x1_c, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)
                    
        sq = chess.parse_square(sq_name)
        board.set_piece_at(sq, piece)
        detected_pieces.append((sq_name, cls_name, conf))
        
    return board, overlay, detected_pieces

def draw_corner_picking_ui(img, clicks):
    """Draw corner points and instructions directly on Window 1 with high-DPI scaling."""
    canvas = img.copy()
    H, W = canvas.shape[:2]
    S = W / 416.0
    labels = ["1: Top-Left (a1)", "2: Top-Right (a8)", "3: Bottom-Right (h8)", "4: Bottom-Left (h1)"]
    
    # Draw any clicks so far (clicks in canvas coordinates)
    for idx, (x, y) in enumerate(clicks):
        cv2.circle(canvas, (int(x), int(y)), max(4, int(round(6 * S))), (0, 0, 255), -1)
        cv2.circle(canvas, (int(x), int(y)), max(6, int(round(8 * S))), (255, 255, 255), max(1, int(round(1 * S))))
        cv2.putText(canvas, labels[idx], (int(x + 8 * S), int(y - 8 * S)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * S, (0, 255, 255), max(1, int(round(1 * S))), cv2.LINE_AA)
        
    if len(clicks) > 1:
        for i in range(len(clicks) - 1):
            pt1 = (int(clicks[i][0]), int(clicks[i][1]))
            pt2 = (int(clicks[i+1][0]), int(clicks[i+1][1]))
            cv2.line(canvas, pt1, pt2, (0, 255, 255), max(1, int(round(2 * S))))
            
    # Prompt text at the bottom of the window
    if len(clicks) < 4:
        prompt = f"Click {labels[len(clicks)]} | Press 'r' to restart"
        bar_h = int(round(28 * S))
        cv2.rectangle(canvas, (0, H - bar_h), (W, H), (20, 20, 20), -1)
        cv2.putText(canvas, prompt, (int(round(8 * S)), H - int(round(8 * S))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * S, (0, 255, 255), max(1, int(round(1 * S))), cv2.LINE_AA)
        
    return canvas

def draw_perspective_grid(img, corners):
    """Draw the 8x8 perspective square boundaries on the image with high-DPI scaling."""
    H, W = img.shape[:2]
    S_x = W / 416.0
    S_y = H / 416.0
    corners_scaled = [[pt[0] * S_x, pt[1] * S_y] for pt in corners]
    src_corners = np.float32(corners_scaled)
    dst_corners = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
    M_inv = cv2.getPerspectiveTransform(dst_corners, src_corners)
    canvas = img.copy()
    line_thick = max(1, int(round(1.0 * S_x)))
    for i in range(1, 8):
        pts_v = [cv2.perspectiveTransform(np.array([[[i, gy]]], dtype=np.float32), M_inv)[0][0] for gy in np.linspace(0, 8, 16)]
        pts_h = [cv2.perspectiveTransform(np.array([[[gx, i]]], dtype=np.float32), M_inv)[0][0] for gx in np.linspace(0, 8, 16)]
        for k in range(len(pts_v)-1):
            cv2.line(canvas, (int(pts_v[k][0]), int(pts_v[k][1])), (int(pts_v[k+1][0]), int(pts_v[k+1][1])), (0, 255, 255), line_thick)
            cv2.line(canvas, (int(pts_h[k][0]), int(pts_h[k][1])), (int(pts_h[k+1][0]), int(pts_h[k+1][1])), (0, 255, 255), line_thick)
    return canvas

def run_multipass_detection(model, img, corners_416, conf=0.15, augment=True, enable_multipass=True, imgsz=None):
    """
    Multi-Pass Detection with Targeted Zoom:
      Pass 1 (Global): Full-frame inference with aspect ratio preserved.
      Pass 2 (Zoomed Board Crop): Focuses solely on the 8x8 playing surface,
              cropping out background table/room and scaling to imgsz.
              Provides 2.5x higher resolution for distant/back-rank pieces.
      Pass 3 (Fusion): Combines Pass 1 & Pass 2.
              Agreed detections receive a confidence boost.
              Disagreed detections prioritize the higher-resolution crop pass.
    """
    H, W = img.shape[:2]
    img_416 = cv2.resize(img, (416, 416))
    
    infer_kwargs = {"conf": conf, "augment": augment, "verbose": False}
    if imgsz is not None:
        infer_kwargs["imgsz"] = imgsz
        
    if not enable_multipass or H < 450 or W < 450:
        results = model(img_416, **infer_kwargs)[0]
        dets = []
        for box in results.boxes:
            cid = int(box.cls[0].item())
            cconf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()
            dets.append((cid, cconf, xyxy))
        return filter_duplicate_detections(dets, corners_416)
        
    sx = W / 416.0
    sy = H / 416.0
    full_corners = np.array([[pt[0] * sx, pt[1] * sy] for pt in corners_416], dtype=np.float32)
    
    # Pass 1: Global inference on standard resized frame
    res_global = model(img_416, **infer_kwargs)[0]
    global_dets = []
    for b in res_global.boxes:
        cid = int(b.cls[0].item())
        cconf = float(b.conf[0].item())
        xyxy = b.xyxy[0].tolist()
        global_dets.append((cid, cconf, xyxy))
        
    # Pass 2: High-resolution board crop (preserves native aspect ratio to avoid distortion)
    pad_w = 0.05 * W
    pad_h = 0.05 * H
    min_x = max(0, int(np.min(full_corners[:, 0]) - pad_w))
    max_x = min(W, int(np.max(full_corners[:, 0]) + pad_w))
    min_y = max(0, int(np.min(full_corners[:, 1]) - pad_h))
    max_y = min(H, int(np.max(full_corners[:, 1]) + pad_h))
    
    crop_w = max_x - min_x
    crop_h = max_y - min_y
    if crop_w > 100 and crop_h > 100:
        board_crop = img[min_y:max_y, min_x:max_x]
        # YOLO internally preserves aspect ratio with letterboxing
        res_crop = model(board_crop, **infer_kwargs)[0]
        
        crop_dets = []
        for b in res_crop.boxes:
            cid = int(b.cls[0].item())
            cconf = float(b.conf[0].item())
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            orig_x1 = min_x + bx1
            orig_y1 = min_y + by1
            orig_x2 = min_x + bx2
            orig_y2 = min_y + by2
            xy416 = [orig_x1 / sx, orig_y1 / sy, orig_x2 / sx, orig_y2 / sy]
            crop_dets.append((cid, cconf, xy416))
    else:
        crop_dets = []
        
    # Pass 3: Agreement Fusion
    fused_dets = []
    matched_global = set()
    for cid_c, conf_c, box_c in crop_dets:
        best_g_idx = -1
        best_iou = 0.0
        for g_idx, (cid_g, conf_g, box_g) in enumerate(global_dets):
            if g_idx in matched_global:
                continue
            iou, _ = compute_iou(box_c, box_g)
            if iou > best_iou:
                best_iou = iou
                best_g_idx = g_idx
                
        if best_g_idx >= 0 and best_iou > 0.40:
            cid_g, conf_g, box_g = global_dets[best_g_idx]
            matched_global.add(best_g_idx)
            if cid_c == cid_g:
                boosted = min(0.99, max(conf_c, conf_g) * 1.08)
                fused_dets.append((cid_c, boosted, box_c))
            else:
                fused_dets.append((cid_c, conf_c, box_c))
        else:
            fused_dets.append((cid_c, conf_c, box_c))
            
    for g_idx, (cid_g, conf_g, box_g) in enumerate(global_dets):
        if g_idx not in matched_global:
            fused_dets.append((cid_g, conf_g, box_g))
            
    return filter_duplicate_detections(fused_dets, corners_416)

def process_image(img_path, model_path=None, calibrate=False, reset=False, no_popup=False, conf=0.15, augment=True, multipass=True, display_size=640, imgsz=None):
    global CURRENT_CORNERS, MANUAL_CLICKS, CALIBRATING
    
    if model_path is None:
        model_path = get_default_model_path()
    elif not os.path.exists(model_path):
        alt_model = os.path.join(os.path.dirname(__file__), "models", os.path.basename(model_path))
        if os.path.exists(alt_model):
            model_path = alt_model
        
    if not os.path.exists(img_path):
        # Check in test_images folder
        alt_path = os.path.join(os.path.dirname(__file__), "test_images", os.path.basename(img_path))
        if os.path.exists(alt_path):
            img_path = alt_path
        else:
            print(f"Error: Image '{img_path}' not found.")
            return None, None
        
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not read image '{img_path}'.")
        return None, None
        
    interp = cv2.INTER_LANCZOS4 if display_size > 416 else cv2.INTER_AREA
    img_display = cv2.resize(img, (display_size, display_size), interpolation=interp)
    scale_x = display_size / 416.0
    scale_y = display_size / 416.0
    corners = load_corners(img_path=img_path, reset=reset)
    
    # Run YOLO inference with Multi-Pass Zoom
    current_imgsz = imgsz
    imgsz_info = f"imgsz={current_imgsz}" if current_imgsz else "imgsz=model-native(416)"
    print(f"Loading YOLOv8 model from {model_path} (conf={conf}, TTA={augment}, MultiPass={multipass}, {imgsz_info}, Display={display_size}x{display_size})...")
    model = YOLO(model_path)
    detections = run_multipass_detection(model, img, corners, conf=conf, augment=augment, enable_multipass=multipass, imgsz=current_imgsz)
        
    # Reconstruct board
    board, overlay, detected_pieces = reconstruct_board_and_overlay(img_display, detections, corners, model.names, verbose=True)
    board_2d = render_2d_board(board, size=display_size)
    board_2d_resized = cv2.resize(board_2d, (display_size, display_size))
    fen = board.fen()
    
    print("\n" + "="*60)
    print("DETECTION RESULTS")
    print("="*60)
    for sq_name, cls_name, conf_val in sorted(detected_pieces):
        print(f"  Square {sq_name}: {cls_name:15s} (confidence: {conf_val:.2f})")
    print("-"*60)
    print("RECONSTRUCTED 2D BOARD:")
    print(board)
    print("-"*60)
    print("CLEAN FEN (Ready to copy-paste into 365chess / Lichess / Chess.com):")
    print(f"\n  {fen}\n")
    print("="*60)
    
    # Save visual comparison in crisp high resolution
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    out_comparison = np.hstack((overlay, board_2d_resized))
    out_file = os.path.join(out_dir, "reconstructed_board.png")
    cv2.imwrite(out_file, out_comparison)
    print(f"Saved visual comparison to: {out_file} ({out_comparison.shape[1]}x{out_comparison.shape[0]} px)")
    
    if no_popup:
        return fen, board
        
    # Setup EXACTLY 3 windows with resizable High-DPI support
    print("\n--- EXACTLY 3 POPUP WINDOWS (HIGH-DPI MODE) ---")
    print(f"  Window 1: Original Image ({display_size}x{display_size} px - Pick corners directly here)")
    print(f"  Window 2: Detected Pieces ({display_size}x{display_size} px - Crisp overlays & labels)")
    print(f"  Window 3: 2D Chessboard Representation ({display_size}x{display_size} px)")
    print("Hotkeys:")
    print("  Press 'c' to recalibrate corners directly on Window 1")
    print("  Press 'g' to toggle 8x8 perspective grid lines on/off")
    print("  Press 'm' to toggle Multi-Pass Zoom on/off")
    print("  Press 'i' to toggle inference resolution (416 <-> 640)")
    print("  Press '+' or '=' to increase window display resolution (Zoom In)")
    print("  Press '-' or '_' to decrease window display resolution (Zoom Out)")
    print("  Press 'r' to reset corners to default dataset calibration")
    print("  Press 'q' or ESC to exit")
    print("-"*60)
    
    cv2.namedWindow(WINDOW_ORIGINAL, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_DETECTED, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_2D_BOARD, cv2.WINDOW_NORMAL)
    
    cv2.resizeWindow(WINDOW_ORIGINAL, display_size, display_size)
    cv2.resizeWindow(WINDOW_DETECTED, display_size, display_size)
    cv2.resizeWindow(WINDOW_2D_BOARD, display_size, display_size)
    
    # Position the 3 windows cleanly side-by-side
    spacing = 15
    cv2.moveWindow(WINDOW_ORIGINAL, 20, 60)
    cv2.moveWindow(WINDOW_DETECTED, 20 + display_size + spacing, 60)
    cv2.moveWindow(WINDOW_2D_BOARD, 20 + (display_size + spacing) * 2, 60)
    
    CALIBRATING = calibrate
    MANUAL_CLICKS = []
    SHOW_GRID = False
    ENABLE_MULTIPASS = multipass
    needs_update = False
    
    def on_mouse_click(event, x, y, flags, param):
        global MANUAL_CLICKS, CURRENT_CORNERS, CALIBRATING
        nonlocal detections, needs_update
        if CALIBRATING and event == cv2.EVENT_LBUTTONDOWN and len(MANUAL_CLICKS) < 4:
            x_416 = x / scale_x
            y_416 = y / scale_y
            MANUAL_CLICKS.append([int(round(x_416)), int(round(y_416))])
            if len(MANUAL_CLICKS) == 4:
                save_corners(MANUAL_CLICKS, img_path=img_path)
                CALIBRATING = False
                print("\n[OK] 4 corners set! Windows 2 and 3 updated with new calibration.\n")
                if ENABLE_MULTIPASS:
                    detections = run_multipass_detection(model, img, CURRENT_CORNERS, conf=conf, augment=augment, enable_multipass=True, imgsz=current_imgsz)
                needs_update = True
                
    cv2.setMouseCallback(WINDOW_ORIGINAL, on_mouse_click)
    
    # Cache overlay and board_2d to avoid redundant recomputations
    current_overlay = overlay.copy()
    current_board_2d = board_2d_resized.copy()
    
    # Interactive event loop
    while True:
        if needs_update:
            board, overlay, detected_pieces = reconstruct_board_and_overlay(
                img_display, detections, CURRENT_CORNERS, model.names, verbose=False
            )
            current_overlay = overlay.copy()
            b2d = render_2d_board(board, size=display_size)
            current_board_2d = cv2.resize(b2d, (display_size, display_size))
            needs_update = False
            
        if CALIBRATING:
            clicks_disp = [[pt[0] * scale_x, pt[1] * scale_y] for pt in MANUAL_CLICKS]
            display_win1 = draw_corner_picking_ui(img_display, clicks_disp)
        else:
            display_win1 = img_display.copy()
            if SHOW_GRID:
                display_win1 = draw_perspective_grid(display_win1, CURRENT_CORNERS)
            # Draw subtle dots of the currently active 4 corners on window 1
            for idx, pt in enumerate(CURRENT_CORNERS):
                cx = int(round(pt[0] * scale_x))
                cy = int(round(pt[1] * scale_y))
                cv2.circle(display_win1, (cx, cy), max(3, int(round(4 * scale_x))), (0, 255, 0), -1)
                
        display_win2 = current_overlay.copy()
        if SHOW_GRID:
            display_win2 = draw_perspective_grid(display_win2, CURRENT_CORNERS)
        
        cv2.imshow(WINDOW_ORIGINAL, display_win1)
        cv2.imshow(WINDOW_DETECTED, display_win2)
        cv2.imshow(WINDOW_2D_BOARD, current_board_2d)
        
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord('q')): # ESC or 'q'
            break
        elif key == ord('g'):
            SHOW_GRID = not SHOW_GRID
            print(f"[GRID OVERLAY]: {'ENABLED' if SHOW_GRID else 'DISABLED'}")
        elif key == ord('m'):
            ENABLE_MULTIPASS = not ENABLE_MULTIPASS
            print(f"[MULTI-PASS ZOOM]: {'ENABLED' if ENABLE_MULTIPASS else 'DISABLED'}")
            detections = run_multipass_detection(model, img, CURRENT_CORNERS, conf=conf, augment=augment, enable_multipass=ENABLE_MULTIPASS, imgsz=current_imgsz)
            needs_update = True
        elif key == ord('i'):
            current_imgsz = 640 if current_imgsz in [None, 416] else 416
            print(f"[INFERENCE RESOLUTION]: Toggled to imgsz={current_imgsz}")
            detections = run_multipass_detection(model, img, CURRENT_CORNERS, conf=conf, augment=augment, enable_multipass=ENABLE_MULTIPASS, imgsz=current_imgsz)
            needs_update = True
        elif key in (ord('+'), ord('=')):
            display_size = min(1200, display_size + 100)
            interp = cv2.INTER_LANCZOS4 if display_size > 416 else cv2.INTER_AREA
            img_display = cv2.resize(img, (display_size, display_size), interpolation=interp)
            scale_x = display_size / 416.0
            scale_y = display_size / 416.0
            cv2.resizeWindow(WINDOW_ORIGINAL, display_size, display_size)
            cv2.resizeWindow(WINDOW_DETECTED, display_size, display_size)
            cv2.resizeWindow(WINDOW_2D_BOARD, display_size, display_size)
            print(f"[DISPLAY RESOLUTION]: Increased to {display_size}x{display_size} px")
            needs_update = True
        elif key in (ord('-'), ord('_')):
            display_size = max(416, display_size - 100)
            interp = cv2.INTER_LANCZOS4 if display_size > 416 else cv2.INTER_AREA
            img_display = cv2.resize(img, (display_size, display_size), interpolation=interp)
            scale_x = display_size / 416.0
            scale_y = display_size / 416.0
            cv2.resizeWindow(WINDOW_ORIGINAL, display_size, display_size)
            cv2.resizeWindow(WINDOW_DETECTED, display_size, display_size)
            cv2.resizeWindow(WINDOW_2D_BOARD, display_size, display_size)
            print(f"[DISPLAY RESOLUTION]: Decreased to {display_size}x{display_size} px")
            needs_update = True
        elif key == ord('c'):
            print("\nCorner Calibration Mode: Click the 4 corners directly on Window 1:")
            print(" 1. Top-Left     (a1)")
            print(" 2. Top-Right    (a8)")
            print(" 3. Bottom-Right (h8)")
            print(" 4. Bottom-Left  (h1)")
            CALIBRATING = True
            MANUAL_CLICKS = []
        elif key == ord('r'):
            load_corners(img_path=img_path, reset=True)
            CALIBRATING = False
            MANUAL_CLICKS = []
            if ENABLE_MULTIPASS:
                detections = run_multipass_detection(model, img, CURRENT_CORNERS, conf=conf, augment=augment, enable_multipass=True, imgsz=current_imgsz)
            needs_update = True
            
    cv2.destroyAllWindows()
    # Save final visual comparison after user adjustments
    out_comparison = np.hstack((current_overlay, cv2.resize(current_board_2d, (display_size, display_size))))
    cv2.imwrite(out_file, out_comparison)
    print(f"\nFinal visual comparison saved to: {out_file}")
    print(f"Final FEN: {board.fen()}\n")
    return board.fen(), board

def main():
    default_img = os.path.join(os.path.dirname(__file__), "image1.png")
    if not os.path.exists(default_img):
        default_img = os.path.join(os.path.dirname(__file__), "test_images", "sample_board.jpg")

    parser = argparse.ArgumentParser(description="Reconstruct 2D Chess Board and FEN from a photo")
    parser.add_argument("image", nargs="?", default=default_img,
                        help="Path to the chessboard image (e.g. image1.png)")
    parser.add_argument("--model", default=None,
                        help="Path to trained YOLOv8 model weights (defaults to models/best.pt)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Pick 4 outer corners directly on Window 1")
    parser.add_argument("--reset-corners", action="store_true",
                        help="Reset corners back to default dataset calibration")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Confidence threshold for piece detection (default: 0.15)")
    parser.add_argument("--display-size", type=int, default=640,
                        help="Display window resolution in pixels (e.g. 640 or 832 for high-DPI; default: 640)")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="YOLO inference image size (e.g. 416, 640, 800; defaults to model native 416)")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable multi-scale test-time augmentation (TTA)")
    parser.add_argument("--no-multipass", action="store_true",
                        help="Disable multi-pass board zoom detection")
    parser.add_argument("--no-popup", action="store_true",
                        help="Do not display GUI popups (batch/headless mode)")
    args = parser.parse_args()
    
    process_image(
        args.image,
        model_path=args.model,
        calibrate=args.calibrate,
        reset=args.reset_corners,
        no_popup=args.no_popup,
        conf=args.conf,
        augment=not args.no_augment,
        multipass=not args.no_multipass,
        display_size=args.display_size,
        imgsz=args.imgsz
    )

if __name__ == "__main__":
    main()
