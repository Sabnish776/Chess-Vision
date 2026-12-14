import io
import os
import cv2
import json
import base64
import time
import shutil
import numpy as np
from typing import Optional, List
import chess
import chess.engine
import chess.pgn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

# Import vision and reconstruction functions from main
from main import (
    get_default_model_path,
    load_corners,
    save_corners,
    run_multipass_detection,
    reconstruct_board_and_overlay,
    draw_perspective_grid,
    CONFIG_PATH,
    PIECE_MAP,
    FILES
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "test_images")
ENGINE_PATH = os.path.join(BASE_DIR, "engine", "stockfish", "stockfish-linux-x86-64-universal")

# Locate stockfish binary (bundled or system)
if not os.path.exists(ENGINE_PATH):
    system_sf = shutil.which("stockfish")
    if system_sf:
        ENGINE_PATH = system_sf

print(f"[SERVER] Stockfish engine path: {ENGINE_PATH}")
print(f"[SERVER] Loading YOLO model from {get_default_model_path()}...")
GLOBAL_MODEL = YOLO(get_default_model_path())
print("[SERVER] YOLO model loaded successfully!")

app = FastAPI(title="Chess Vision & Analysis Studio", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class AnalyzeRequest(BaseModel):
    fen: str
    depth: int = 15
    time_limit: float = 0.2

class ValidateMoveRequest(BaseModel):
    fen: str
    from_sq: str
    to_sq: str
    promotion: Optional[str] = None

class LoadPgnRequest(BaseModel):
    pgn: str
    initial_fen: Optional[str] = None

class LegalMovesRequest(BaseModel):
    fen: str

class CalibrateRequest(BaseModel):
    image_name: str
    corners: List[List[float]]
    multipass: bool = True
    conf: float = 0.15
    imgsz: Optional[int] = 416
    show_grid: bool = False
    display_size: int = 640

def get_stockfish_engine():
    if os.path.exists(ENGINE_PATH):
        try:
            return chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
        except Exception as e:
            print(f"[ERROR] Could not start Stockfish: {e}")
            return None
    return None

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Chess Vision Studio</h1><p>Frontend index.html is being prepared...</p>"

@app.get("/api/samples")
async def list_sample_images():
    samples = []
    if os.path.exists(TEST_IMAGES_DIR):
        for fname in sorted(os.listdir(TEST_IMAGES_DIR)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                fpath = os.path.join(TEST_IMAGES_DIR, fname)
                size_kb = os.path.getsize(fpath) / 1024
                samples.append({
                    "name": fname,
                    "size_kb": round(size_kb, 1)
                })
    return {"samples": samples}

@app.post("/api/detect")
async def detect_chessboard(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    multipass: bool = Form(True),
    conf: float = Form(0.15),
    imgsz: Optional[int] = Form(None),
    show_grid: bool = Form(False),
    display_size: int = Form(640),
    custom_corners: Optional[str] = Form(None)
):
    t0 = time.time()
    img_name = "upload.png"
    img = None
    
    if file and file.filename:
        img_name = file.filename
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif sample_name:
        img_name = sample_name
        sample_path = os.path.join(TEST_IMAGES_DIR, sample_name)
        if os.path.exists(sample_path):
            img = cv2.imread(sample_path)
        else:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found")
            
    if img is None:
        raise HTTPException(status_code=400, detail="No valid image provided.")
        
    H, W = img.shape[:2]
    
    # Determine corners
    if custom_corners:
        try:
            corners_416 = json.loads(custom_corners)
        except Exception:
            corners_416 = load_corners(img_name)
    else:
        corners_416 = load_corners(img_name)
        
    # Run YOLO multi-pass or single-pass detection
    effective_imgsz = imgsz if imgsz in [416, 640, 800] else None
    detections = run_multipass_detection(
        GLOBAL_MODEL,
        img,
        corners_416,
        conf=conf,
        augment=True,
        enable_multipass=multipass,
        imgsz=effective_imgsz
    )
    
    # Render overlay on high-DPI display canvas
    interp = cv2.INTER_LANCZOS4 if display_size > 416 else cv2.INTER_AREA
    img_canvas = cv2.resize(img, (display_size, display_size), interpolation=interp)
    board, overlay, detected_pieces = reconstruct_board_and_overlay(
        img_canvas,
        detections,
        corners_416,
        GLOBAL_MODEL.names,
        verbose=False
    )
    
    if show_grid:
        overlay = draw_perspective_grid(overlay, corners_416)
        
    # Encode overlay image to base64
    _, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
    overlay_b64 = base64.b64encode(buf).decode("utf-8")
    
    # Calculate stats
    white_cnt = sum(1 for _, cn, _ in detected_pieces if "white" in cn)
    black_cnt = sum(1 for _, cn, _ in detected_pieces if "black" in cn)
    elapsed_ms = round((time.time() - t0) * 1000, 1)
    
    return {
        "fen": board.fen(),
        "image_name": img_name,
        "width": W,
        "height": H,
        "display_size": display_size,
        "overlay_base64": f"data:image/jpeg;base64,{overlay_b64}",
        "corners": corners_416,
        "detected_pieces": [
            {"square": sq, "class_name": cn, "confidence": round(float(c), 3)}
            for sq, cn, c in sorted(detected_pieces)
        ],
        "stats": {
            "total_pieces": len(detected_pieces),
            "white_pieces": white_cnt,
            "black_pieces": black_cnt,
            "elapsed_ms": elapsed_ms
        }
    }

@app.post("/api/calibrate")
async def calibrate_corners(req: CalibrateRequest):
    save_corners(req.corners, img_path=req.image_name)
    return {"status": "ok", "message": f"Calibrated corners saved for {req.image_name}", "corners": req.corners}

@app.post("/api/analyze")
async def analyze_position(req: AnalyzeRequest):
    try:
        board = chess.Board(req.fen)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {e}")
        
    engine = get_stockfish_engine()
    if not engine:
        return {
            "engine_available": False,
            "eval_score": 0.0,
            "eval_str": "+0.0",
            "win_prob": 50.0,
            "best_move": None,
            "lines": []
        }
        
    try:
        limit = chess.engine.Limit(time=req.time_limit, depth=req.depth)
        analysis = engine.analyse(board, limit, multipv=3)
        
        lines = []
        best_move_dict = None
        main_score = 0.0
        main_eval_str = "+0.0"
        win_prob = 50.0
        
        for idx, entry in enumerate(analysis):
            score_obj = entry.get("score")
            score_white = score_obj.white() if score_obj else None
            pv = entry.get("pv", [])
            
            # Format score
            if score_white.is_mate():
                mate_in = score_white.mate()
                eval_str = f"M{mate_in}"
                numeric_score = 100.0 if mate_in > 0 else -100.0
            else:
                cp = score_white.score()
                numeric_score = round(cp / 100.0, 2)
                eval_str = f"{numeric_score:+.2f}"
                
            if idx == 0:
                main_score = numeric_score
                main_eval_str = eval_str
                # Winning probability calculation
                if score_white.is_mate():
                    win_prob = 100.0 if score_white.mate() > 0 else 0.0
                else:
                    cp_val = score_white.score()
                    # Standard win probability formula
                    win_prob = round(100.0 / (1.0 + 10.0 ** (-cp_val / 400.0)), 1)
                    
                if pv:
                    bm = pv[0]
                    best_move_dict = {
                        "uci": bm.uci(),
                        "san": board.san(bm),
                        "from_sq": chess.square_name(bm.from_square),
                        "to_sq": chess.square_name(bm.to_square)
                    }
                    
            # Extract PV line moves in SAN notation
            pv_board = board.copy()
            pv_sans = []
            for m in pv[:6]:
                try:
                    pv_sans.append(pv_board.san(m))
                    pv_board.push(m)
                except Exception:
                    break
                    
            lines.append({
                "rank": idx + 1,
                "score_str": eval_str,
                "score": numeric_score,
                "moves": pv_sans,
                "uci": pv[0].uci() if pv else ""
            })
            
        engine.quit()
        
        return {
            "engine_available": True,
            "engine_name": "Stockfish 17 (Universal)",
            "eval_score": main_score,
            "eval_str": main_eval_str,
            "win_prob": win_prob,
            "best_move": best_move_dict,
            "lines": lines,
            "is_check": board.is_check(),
            "is_game_over": board.is_game_over()
        }
    except Exception as e:
        if engine:
            try:
                engine.quit()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Stockfish analysis failed: {e}")

@app.post("/api/legal-moves")
async def get_legal_moves(req: LegalMovesRequest):
    try:
        board = chess.Board(req.fen)
        moves_map = {}
        for m in board.legal_moves:
            from_sq = chess.square_name(m.from_square)
            to_sq = chess.square_name(m.to_square)
            if from_sq not in moves_map:
                moves_map[from_sq] = []
            if to_sq not in moves_map[from_sq]:
                moves_map[from_sq].append(to_sq)
        return {
            "legal_moves": moves_map,
            "turn": "w" if board.turn == chess.WHITE else "b",
            "is_check": board.is_check(),
            "is_game_over": board.is_game_over()
        }
    except Exception:
        return {"legal_moves": {}, "turn": "w", "is_check": False, "is_game_over": False}

@app.post("/api/load-pgn")
async def load_pgn(req: LoadPgnRequest):
    pgn_str = req.pgn.strip()
    if not pgn_str:
        raise HTTPException(status_code=400, detail="Empty PGN string")
        
    # Attempt 1: Standard PGN parser
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_str))
        if game is not None and (game.headers or list(game.mainline_moves())):
            board = game.board()
            fens = [board.fen()]
            moves = []
            for move in game.mainline_moves():
                san = board.san(move)
                board.push(move)
                fens.append(board.fen())
                moves.append(san)
            if moves:
                return {
                    "success": True,
                    "headers": dict(game.headers),
                    "moves": moves,
                    "fens": fens,
                    "initial_fen": fens[0],
                    "final_fen": fens[-1]
                }
    except Exception:
        pass
        
    # Attempt 2: Fallback for raw move lists (e.g. "1. e4 e5 2. Nf3 Nc6" or "e4 e5 Nf3")
    try:
        import re
        board = chess.Board(req.initial_fen) if req.initial_fen else chess.Board()
        fens = [board.fen()]
        moves = []
        cleaned_text = pgn_str
        cleaned_text = re.sub(r'\{[^}]*\}', '', cleaned_text)
        cleaned_text = re.sub(r'\$[0-9]+', '', cleaned_text)
        tokens = cleaned_text.split()
        for token in tokens:
            t = token.rstrip('.').strip()
            if not t or t.isdigit() or t.endswith('...') or t in ['1-0', '0-1', '1/2-1/2', '*']:
                continue
            # Try SAN
            try:
                move = board.parse_san(t)
                san = board.san(move)
                board.push(move)
                moves.append(san)
                fens.append(board.fen())
                continue
            except Exception:
                pass
            # Try UCI (e.g. e2e4)
            try:
                move = chess.Move.from_uci(t)
                if move in board.legal_moves:
                    san = board.san(move)
                    board.push(move)
                    moves.append(san)
                    fens.append(board.fen())
            except Exception:
                pass
                
        if moves:
            return {
                "success": True,
                "headers": {},
                "moves": moves,
                "fens": fens,
                "initial_fen": fens[0],
                "final_fen": fens[-1]
            }
        raise HTTPException(status_code=400, detail="Could not parse any chess moves from PGN string")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"PGN parse error: {e}")

@app.post("/api/validate-move")
async def validate_move(req: ValidateMoveRequest):
    try:
        board = chess.Board(req.fen)
    except Exception as e:
        return {"legal": False, "message": f"Invalid board state: {e}"}

    try:
        from_sq = chess.parse_square(req.from_sq)
        to_sq = chess.parse_square(req.to_sq)
    except ValueError:
        return {"legal": False, "message": f"Invalid square notation: {req.from_sq} or {req.to_sq}"}

    piece = board.piece_at(from_sq)
    if not piece:
        return {"legal": False, "message": f"No piece on {req.from_sq}"}

    # Turn validation
    if (piece.color == chess.WHITE and board.turn != chess.WHITE) or (piece.color == chess.BLACK and board.turn != chess.BLACK):
        turn_str = "White" if board.turn == chess.WHITE else "Black"
        return {"legal": False, "message": f"Not your turn (it is {turn_str}'s turn to move)"}

    # Pawn promotion handling:
    # In chess, a move has a promotion piece IF AND ONLY IF a pawn reaches rank 8 (white) or rank 1 (black).
    # Setting promotion on non-promoting moves (e.g. e2-e4) makes python-chess mark them as illegal!
    to_rank = chess.square_rank(to_sq)
    is_pawn_promo = piece.piece_type == chess.PAWN and (to_rank == 7 or to_rank == 0)
    
    promo_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
    if is_pawn_promo:
        promo = promo_map.get(req.promotion.lower() if req.promotion else "q", chess.QUEEN)
    else:
        promo = None

    move = chess.Move(from_sq, to_sq, promotion=promo)

    if move in board.legal_moves:
        san = board.san(move)
        board.push(move)
        return {
            "legal": True,
            "san": san,
            "new_fen": board.fen(),
            "is_check": board.is_check(),
            "is_checkmate": board.is_checkmate(),
            "is_stalemate": board.is_stalemate(),
            "turn": "white" if board.turn == chess.WHITE else "black"
        }

    # If the move is not legal, provide a helpful diagnostic reason
    if move in board.pseudo_legal_moves:
        if board.is_check():
            message = "Illegal move: King is in check and must be defended"
        else:
            message = "Illegal move: King would be in check"
    else:
        target_piece = board.piece_at(to_sq)
        if target_piece and target_piece.color == piece.color:
            message = f"Cannot capture your own piece on {req.to_sq}"
        else:
            message = f"Illegal move: {req.from_sq} to {req.to_sq}"

    return {"legal": False, "message": message}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
