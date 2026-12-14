/**
 * CHESS VISION & ANALYSIS STUDIO - CLIENT APP
 * Inspired by Chess.com Position Setup & Stockfish Analysis
 */

// Global State
const state = {
  // Initial standard starting position
  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  board: Array(8).fill(null).map(() => Array(8).fill(null)),
  turn: "w",
  castling: { K: true, Q: true, k: true, q: true },
  enPassant: "-",
  halfmove: 0,
  fullmove: 1,
  
  // History & Live PGN
  history: ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"],
  historyIndex: 0,
  pgnMoves: [],
  legalMovesCache: {},
  
  // Pipeline Flags & Settings
  multipass: true,
  grid: false,
  imgsz: 416,
  displaySize: 640,
  conf: 0.15,
  currentImageName: null,
  currentImageFile: null,
  
  // Interactive Calibration
  calibrating: false,
  clickCalibrationMode: false,
  clickPoints: [],
  corners: [[99, 66], [311, 71], [385, 354], [34, 354]], // in 416 space
  
  // Drag & Drop / Stamp / Selection
  stampPiece: null,
  draggingPiece: null,
  dragOrigin: null, // { r, c, sq } or { fromPalette: true, piece: 'P' }
  selectedSquare: null, // { r, c, sq }
  
  // Engine
  bestMove: null,
  analyzing: false,
  engineEnabled: true
};

// Piece Mappings (FEN char -> SVG filename)
const PIECE_IMAGES = {
  'p': '/static/pieces/bP.svg',
  'b': '/static/pieces/bB.svg',
  'n': '/static/pieces/bN.svg',
  'r': '/static/pieces/bR.svg',
  'q': '/static/pieces/bQ.svg',
  'k': '/static/pieces/bK.svg',
  'P': '/static/pieces/wP.svg',
  'B': '/static/pieces/wB.svg',
  'N': '/static/pieces/wN.svg',
  'R': '/static/pieces/wR.svg',
  'Q': '/static/pieces/wQ.svg',
  'K': '/static/pieces/wK.svg'
};

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];

// ==========================================================================
// INITIALIZATION
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
  initChessBoard();
  initPiecePalette();
  initEventListeners();
  initHotkeys();
  
  // Initial parse of starting position (standard chess starting board)
  parseFen(state.fen);
  state.history = [state.fen];
  state.historyIndex = 0;
  state.pgnMoves = [];
  
  renderBoard();
  updateNavButtonsState();
  updateLiveMoveList();
  
  // Initialize clean placeholder on vision canvas (no preloaded images)
  initVisionPlaceholder();
  
  // Run initial Stockfish analysis on the starting board
  triggerAnalysis();
});

// ==========================================================================
// CHESSBOARD RENDERING & INTERACTIVE PLAY (LIKE CHESS.COM)
// ==========================================================================
function initChessBoard() {
  const boardEl = document.getElementById('chessBoard');
  boardEl.innerHTML = '';
  
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const sq = document.createElement('div');
      const isLight = (r + c) % 2 === 0;
      sq.className = `board-square ${isLight ? 'light' : 'dark'}`;
      sq.dataset.row = r;
      sq.dataset.col = c;
      sq.dataset.sq = `${FILES[c]}${8 - r}`;
      
      // Coordinates text matching Chess.com:
      // Ranks 8-1 on the a-file (left edge) at top-left
      if (c === 0) {
        const rankLbl = document.createElement('span');
        rankLbl.className = 'square-coord coord-rank';
        rankLbl.textContent = 8 - r;
        sq.appendChild(rankLbl);
      }
      // Files a-h on rank 1 (bottom edge) at bottom-right
      if (r === 7) {
        const fileLbl = document.createElement('span');
        fileLbl.className = 'square-coord coord-file';
        fileLbl.textContent = FILES[c];
        sq.appendChild(fileLbl);
      }
      
      // Click handlers
      sq.addEventListener('click', (e) => onSquareClick(r, c, e));
      sq.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        removePieceAt(r, c);
      });
      
      // HTML5 Drag and drop
      sq.addEventListener('dragover', (e) => {
        e.preventDefault();
        sq.classList.add('selected');
      });
      sq.addEventListener('dragleave', () => {
        if (!state.selectedSquare || state.selectedSquare.r !== r || state.selectedSquare.c !== c) {
          sq.classList.remove('selected');
        }
      });
      sq.addEventListener('drop', (e) => onSquareDrop(r, c, e));
      
      boardEl.appendChild(sq);
    }
  }
}

function renderBoard() {
  const boardEl = document.getElementById('chessBoard');
  const squares = boardEl.getElementsByClassName('board-square');
  
  for (let i = 0; i < squares.length; i++) {
    const sq = squares[i];
    const r = parseInt(sq.dataset.row);
    const c = parseInt(sq.dataset.col);
    
    // Remove existing piece img if present
    const existingImg = sq.querySelector('.chess-piece-img');
    if (existingImg) existingImg.remove();
    sq.classList.remove('selected', 'target-move', 'target-capture');
    
    const piece = state.board[r][c];
    if (piece && PIECE_IMAGES[piece]) {
      const img = document.createElement('img');
      img.src = PIECE_IMAGES[piece];
      img.className = 'chess-piece-img';
      img.draggable = true;
      
      img.addEventListener('dragstart', (e) => {
        const isWhitePiece = (piece === piece.toUpperCase());
        const isWhiteTurn = (state.turn === 'w');
        if (isWhitePiece !== isWhiteTurn) {
          e.preventDefault();
          showToast(`It is ${isWhiteTurn ? "White" : "Black"}'s turn to move`);
          return;
        }
        state.draggingPiece = piece;
        state.dragOrigin = { r, c, sq: sq.dataset.sq };
        e.dataTransfer.setData('text/plain', piece);
        setTimeout(() => img.style.opacity = '0.3', 0);
        selectPieceSquare(r, c, sq.dataset.sq);
      });
      
      img.addEventListener('dragend', () => {
        img.style.opacity = '1';
        clearBoardHighlights();
      });
      
      sq.appendChild(img);
    }
  }
  
  updateCapturedPieces();
  updateFenInput();
  updateExternalLinks();
  drawBestMoveArrow();
}

// Calculate captured pieces & material advantage matching user screenshot
function updateCapturedPieces() {
  const initialCounts = {
    w: { 'P': 8, 'N': 2, 'B': 2, 'R': 2, 'Q': 1 },
    b: { 'p': 8, 'n': 2, 'b': 2, 'r': 2, 'q': 1 }
  };
  const pieceValues = { 'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9 };
  
  const currentCounts = {
    w: { 'P': 0, 'N': 0, 'B': 0, 'R': 0, 'Q': 0 },
    b: { 'p': 0, 'n': 0, 'b': 0, 'r': 0, 'q': 0 }
  };
  
  let whiteMaterial = 0;
  let blackMaterial = 0;
  
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const p = state.board[r][c];
      if (!p || p === 'k' || p === 'K') continue;
      if (p === p.toUpperCase()) {
        currentCounts.w[p] = (currentCounts.w[p] || 0) + 1;
        whiteMaterial += pieceValues[p.toLowerCase()] || 0;
      } else {
        currentCounts.b[p] = (currentCounts.b[p] || 0) + 1;
        blackMaterial += pieceValues[p] || 0;
      }
    }
  }
  
  // White captured pieces (black pieces captured by white)
  const whiteCapturedEl = document.getElementById('whiteCapturedPieces');
  const whiteAdvEl = document.getElementById('whiteAdvantage');
  if (whiteCapturedEl) {
    whiteCapturedEl.innerHTML = '';
    const order = ['p', 'n', 'b', 'r', 'q'];
    order.forEach(p => {
      const captured = Math.max(0, (initialCounts.b[p] || 0) - (currentCounts.b[p] || 0));
      for (let i = 0; i < captured; i++) {
        const img = document.createElement('img');
        img.src = PIECE_IMAGES[p];
        img.className = 'captured-piece-mini';
        img.alt = p;
        whiteCapturedEl.appendChild(img);
      }
    });
  }
  
  // Black captured pieces (white pieces captured by black)
  const blackCapturedEl = document.getElementById('blackCapturedPieces');
  const blackAdvEl = document.getElementById('blackAdvantage');
  if (blackCapturedEl) {
    blackCapturedEl.innerHTML = '';
    const order = ['P', 'N', 'B', 'R', 'Q'];
    order.forEach(p => {
      const captured = Math.max(0, (initialCounts.w[p] || 0) - (currentCounts.w[p] || 0));
      for (let i = 0; i < captured; i++) {
        const img = document.createElement('img');
        img.src = PIECE_IMAGES[p];
        img.className = 'captured-piece-mini';
        img.alt = p;
        blackCapturedEl.appendChild(img);
      }
    });
  }
  
  if (whiteAdvEl && blackAdvEl) {
    if (whiteMaterial > blackMaterial) {
      whiteAdvEl.textContent = `+${whiteMaterial - blackMaterial}`;
      whiteAdvEl.style.display = 'inline-block';
      blackAdvEl.style.display = 'none';
    } else if (blackMaterial > whiteMaterial) {
      blackAdvEl.textContent = `+${blackMaterial - whiteMaterial}`;
      blackAdvEl.style.display = 'inline-block';
      whiteAdvEl.style.display = 'none';
    } else {
      whiteAdvEl.style.display = 'none';
      blackAdvEl.style.display = 'none';
    }
  }
}

// Handle square click for piece selection, target move dots, and move execution
async function onSquareClick(r, c, e) {
  const sqName = `${FILES[c]}${8 - r}`;
  
  // If in piece stamp mode (from palette in Setup tab), place stamp piece
  if (state.stampPiece) {
    state.board[r][c] = state.stampPiece;
    const newFen = generateFen();
    state.history = [newFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
    return;
  }
  
  // If a piece is already selected
  if (state.selectedSquare) {
    const fromR = state.selectedSquare.r;
    const fromC = state.selectedSquare.c;
    const fromSq = state.selectedSquare.sq;
    
    // Clicked the same square -> deselect
    if (fromR === r && fromC === c) {
      clearSelection();
      return;
    }
    
    // If clicked another piece of the same side, switch selection to that piece
    const targetPiece = state.board[r][c];
    const sourcePiece = state.board[fromR][fromC];
    if (targetPiece && sourcePiece && isSameColor(sourcePiece, targetPiece)) {
      clearSelection();
      await selectPieceSquare(r, c, sqName);
      return;
    }
    
    // Execute move to target square
    const success = await executeMove(fromSq, sqName);
    if (!success) {
      clearSelection();
    }
    return;
  }
  
  // Select piece on square if present
  if (state.board[r][c]) {
    const piece = state.board[r][c];
    const isWhitePiece = (piece === piece.toUpperCase());
    const isWhiteTurn = (state.turn === 'w');
    if (isWhitePiece !== isWhiteTurn) {
      showToast(`It is ${isWhiteTurn ? "White" : "Black"}'s turn to move`);
      return;
    }
    await selectPieceSquare(r, c, sqName);
  }
}

// Select a piece and display target dots / capture rings
async function selectPieceSquare(r, c, sqName) {
  state.selectedSquare = { r, c, sq: sqName };
  highlightSquare(r, c);
  
  const showDots = (movesMap) => {
    const targets = movesMap[sqName] || [];
    targets.forEach(toSq => {
      const toEl = document.querySelector(`.board-square[data-sq="${toSq}"]`);
      if (toEl) {
        const toR = parseInt(toEl.dataset.row);
        const toC = parseInt(toEl.dataset.col);
        if (state.board[toR][toC]) {
          toEl.classList.add('target-capture');
        } else {
          toEl.classList.add('target-move');
        }
      }
    });
  };

  // If already cached for current FEN, show instantly
  if (state.legalMovesCache && state.legalMovesFen === state.fen) {
    showDots(state.legalMovesCache);
    return;
  }
  
  // Otherwise fetch from server and cache
  try {
    const res = await fetch('/api/legal-moves', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fen: state.fen })
    });
    if (res.ok) {
      const data = await res.json();
      state.legalMovesCache = data.legal_moves || {};
      state.legalMovesFen = state.fen;
      showDots(state.legalMovesCache);
    }
  } catch (err) {
    console.warn("Could not fetch legal moves:", err);
  }
}

// Execute move via /api/validate-move and maintain live PGN move history
async function executeMove(fromSq, toSq, promo = null) {
  // If legal moves are cached for current position, validate immediately
  if (state.legalMovesCache && state.legalMovesFen === state.fen) {
    const targets = state.legalMovesCache[fromSq] || [];
    if (!targets.includes(toSq)) {
      showToast(`Illegal move: ${fromSq} to ${toSq}`);
      clearSelection();
      clearBoardHighlights();
      return false;
    }
  }

  try {
    const res = await fetch('/api/validate-move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fen: state.fen,
        from_sq: fromSq,
        to_sq: toSq,
        promotion: promo
      })
    });
    
    const data = await res.json();
    if (!data.legal) {
      showToast(data.message || "Illegal move");
      clearSelection();
      clearBoardHighlights();
      return false;
    }
    
    // If user navigated into earlier history, truncate future moves (branching history)
    if (state.historyIndex < state.history.length - 1) {
      state.history = state.history.slice(0, state.historyIndex + 1);
      state.pgnMoves = state.pgnMoves.slice(0, state.historyIndex);
    }
    
    state.history.push(data.new_fen);
    state.pgnMoves.push(data.san);
    state.historyIndex = state.history.length - 1;
    
    parseFen(data.new_fen);
    clearSelection();
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
    return true;
  } catch (err) {
    console.error("Move execution error:", err);
    clearSelection();
    return false;
  }
}

async function onSquareDrop(r, c, e) {
  e.preventDefault();
  clearBoardHighlights();
  
  if (state.dragOrigin && state.dragOrigin.fromPalette) {
    // Drop from palette (free placement in Setup mode)
    state.board[r][c] = state.dragOrigin.piece;
    const newFen = generateFen();
    state.history = [newFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
  } else if (state.dragOrigin) {
    // Drop piece on target square as a move
    const fromSq = state.dragOrigin.sq;
    const toSq = `${FILES[c]}${8 - r}`;
    if (fromSq !== toSq) {
      await executeMove(fromSq, toSq);
    }
  }
  
  state.draggingPiece = null;
  state.dragOrigin = null;
  clearSelection();
}

function removePieceAt(r, c) {
  state.board[r][c] = null;
  const newFen = generateFen();
  state.history = [newFen];
  state.historyIndex = 0;
  state.pgnMoves = [];
  renderBoard();
  updateNavButtonsState();
  updateLiveMoveList();
  triggerAnalysis();
}

function highlightSquare(r, c) {
  clearBoardHighlights();
  const sq = document.querySelector(`.board-square[data-row="${r}"][data-col="${c}"]`);
  if (sq) sq.classList.add('selected');
}

function clearSelection() {
  state.selectedSquare = null;
  clearBoardHighlights();
}

function clearBoardHighlights() {
  document.querySelectorAll('.board-square').forEach(sq => {
    sq.classList.remove('selected', 'target-move', 'target-capture');
  });
}

function isSameColor(p1, p2) {
  const isP1White = (p1 === p1.toUpperCase());
  const isP2White = (p2 === p2.toUpperCase());
  return isP1White === isP2White;
}

// ==========================================================================
// PIECE SETUP PALETTE (SECTION 3)
// ==========================================================================
function initPiecePalette() {
  document.querySelectorAll('.palette-piece').forEach(item => {
    const piece = item.dataset.piece;
    
    item.addEventListener('dragstart', (e) => {
      state.draggingPiece = piece;
      state.dragOrigin = { fromPalette: true, piece };
      e.dataTransfer.setData('text/plain', piece);
    });
    
    item.addEventListener('click', () => {
      if (state.stampPiece === piece) {
        // Deselect
        state.stampPiece = null;
        item.classList.remove('active-stamp');
      } else {
        document.querySelectorAll('.palette-piece').forEach(p => p.classList.remove('active-stamp'));
        state.stampPiece = piece;
        item.classList.add('active-stamp');
      }
    });
  });
}

// ==========================================================================
// FEN PARSING & GENERATION
// ==========================================================================
function parseFen(fenString) {
  try {
    const parts = fenString.trim().split(/\s+/);
    const placement = parts[0];
    const turn = parts[1] || 'w';
    const castling = parts[2] || '-';
    const enPassant = parts[3] || '-';
    const halfmove = parts[4] || '0';
    const fullmove = parts[5] || '1';
    
    // Clear board
    state.board = Array(8).fill(null).map(() => Array(8).fill(null));
    
    const rows = placement.split('/');
    for (let r = 0; r < 8; r++) {
      let c = 0;
      for (const char of rows[r]) {
        if (/\d/.test(char)) {
          c += parseInt(char, 10);
        } else {
          state.board[r][c] = char;
          c++;
        }
      }
    }
    
    state.turn = turn;
    state.castling = {
      K: castling.includes('K'),
      Q: castling.includes('Q'),
      k: castling.includes('k'),
      q: castling.includes('q')
    };
    state.enPassant = enPassant;
    state.halfmove = parseInt(halfmove, 10);
    state.fullmove = parseInt(fullmove, 10);
    
    syncControlsFromState();
  } catch (err) {
    console.error("Failed to parse FEN:", err);
  }
}

function generateFen() {
  let fen = "";
  for (let r = 0; r < 8; r++) {
    let empty = 0;
    for (let c = 0; c < 8; c++) {
      const piece = state.board[r][c];
      if (piece) {
        if (empty > 0) {
          fen += empty;
          empty = 0;
        }
        fen += piece;
      } else {
        empty++;
      }
    }
    if (empty > 0) fen += empty;
    if (r < 7) fen += "/";
  }
  
  fen += ` ${state.turn}`;
  
  let castling = "";
  if (state.castling.K) castling += "K";
  if (state.castling.Q) castling += "Q";
  if (state.castling.k) castling += "k";
  if (state.castling.q) castling += "q";
  fen += ` ${castling || "-"}`;
  
  fen += ` ${state.enPassant}`;
  fen += ` ${state.halfmove}`;
  fen += ` ${state.fullmove}`;
  
  state.fen = fen;
  return fen;
}

function updateFenInput() {
  const fen = generateFen();
  const input = document.getElementById('fenInput');
  if (input) input.value = fen;
}

function syncControlsFromState() {
  const turnSel = document.getElementById('sideToMoveSelect');
  if (turnSel) turnSel.value = state.turn;
  
  const wk = document.getElementById('castlingWK');
  const wq = document.getElementById('castlingWQ');
  const bk = document.getElementById('castlingBK');
  const bq = document.getElementById('castlingBQ');
  if (wk) wk.checked = state.castling.K;
  if (wq) wq.checked = state.castling.Q;
  if (bk) bk.checked = state.castling.k;
  if (bq) bq.checked = state.castling.q;
}

// ==========================================================================
// MOVE HISTORY NAVIGATION & LIVE PGN LIST
// ==========================================================================
function updateNavButtonsState() {
  const btnStart = document.getElementById('btnNavStart');
  const btnPrev = document.getElementById('btnNavPrev');
  const btnNext = document.getElementById('btnNavNext');
  const btnEnd = document.getElementById('btnNavEnd');
  
  if (!btnStart || !btnPrev || !btnNext || !btnEnd) return;
  
  const total = state.history.length;
  
  // If there are no sequence of moves (e.g. only 1 position), disable all buttons
  if (total <= 1) {
    btnStart.disabled = true;
    btnPrev.disabled = true;
    btnNext.disabled = true;
    btnEnd.disabled = true;
  } else {
    // If at the very start of history
    btnStart.disabled = (state.historyIndex <= 0);
    btnPrev.disabled = (state.historyIndex <= 0);
    // If at the latest move in history
    btnNext.disabled = (state.historyIndex >= total - 1);
    btnEnd.disabled = (state.historyIndex >= total - 1);
  }
}

function goToMoveIndex(targetIndex) {
  if (targetIndex < 0 || targetIndex >= state.history.length) return;
  state.historyIndex = targetIndex;
  
  parseFen(state.history[state.historyIndex]);
  clearSelection();
  renderBoard();
  updateNavButtonsState();
  updateLiveMoveList();
  triggerAnalysis();
}

function updateLiveMoveList() {
  const container = document.getElementById('moveListContainer');
  const emptyEl = document.getElementById('moveListEmpty');
  const tableEl = document.getElementById('moveListTable');
  const countBadge = document.getElementById('moveCountBadge');
  const pgnArea = document.getElementById('pgnTextarea');
  
  if (!tableEl || !emptyEl) return;
  
  const moves = state.pgnMoves || [];
  if (countBadge) countBadge.textContent = `${moves.length} move${moves.length === 1 ? '' : 's'}`;
  
  // Also sync the PGN textarea in Section 3
  if (pgnArea) {
    let pgnStr = "";
    for (let i = 0; i < moves.length; i += 2) {
      const moveNum = Math.floor(i / 2) + 1;
      pgnStr += `${moveNum}. ${moves[i]}`;
      if (i + 1 < moves.length) {
        pgnStr += ` ${moves[i + 1]} `;
      } else {
        pgnStr += ` `;
      }
    }
    pgnArea.value = pgnStr.trim();
  }
  
  if (moves.length === 0) {
    emptyEl.style.display = 'block';
    tableEl.style.display = 'none';
    tableEl.innerHTML = '';
    return;
  }
  
  emptyEl.style.display = 'none';
  tableEl.style.display = 'flex';
  tableEl.innerHTML = '';
  
  // Pair moves: [White SAN, Black SAN]
  for (let i = 0; i < moves.length; i += 2) {
    const moveNum = Math.floor(i / 2) + 1;
    const row = document.createElement('div');
    row.className = 'move-row';
    
    // Move number
    const numEl = document.createElement('span');
    numEl.className = 'move-num';
    numEl.textContent = `${moveNum}.`;
    row.appendChild(numEl);
    
    // White move (history index = i + 1)
    const whiteCell = document.createElement('span');
    whiteCell.className = 'move-cell';
    whiteCell.textContent = moves[i];
    const whitePosIndex = i + 1;
    if (state.historyIndex === whitePosIndex) {
      whiteCell.classList.add('active-move');
    }
    whiteCell.addEventListener('click', () => goToMoveIndex(whitePosIndex));
    row.appendChild(whiteCell);
    
    // Black move (history index = i + 2) if present
    if (i + 1 < moves.length) {
      const blackCell = document.createElement('span');
      blackCell.className = 'move-cell';
      blackCell.textContent = moves[i + 1];
      const blackPosIndex = i + 2;
      if (state.historyIndex === blackPosIndex) {
        blackCell.classList.add('active-move');
      }
      blackCell.addEventListener('click', () => goToMoveIndex(blackPosIndex));
      row.appendChild(blackCell);
    } else {
      const emptyCell = document.createElement('span');
      row.appendChild(emptyCell);
    }
    
    tableEl.appendChild(row);
  }
  
  // Auto-scroll to active move
  const activeEl = tableEl.querySelector('.active-move');
  if (activeEl && container) {
    container.scrollTop = activeEl.offsetTop - container.offsetTop - 20;
  }
}

// ==========================================================================
// STOCKFISH REAL-TIME ANALYSIS
// ==========================================================================
let analysisDebounceTimer = null;

function triggerAnalysis() {
  if (!state.engineEnabled) return;
  clearTimeout(analysisDebounceTimer);
  analysisDebounceTimer = setTimeout(runStockfishAnalysis, 150);
}

async function runStockfishAnalysis() {
  if (!state.engineEnabled) return;
  const fen = generateFen();
  state.analyzing = true;
  const bestMoveSanEl = document.getElementById('bestMoveSan');
  if (bestMoveSanEl) bestMoveSanEl.textContent = "Calculating...";
  
  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fen, depth: 16, time_limit: 0.25 })
    });
    
    if (!res.ok) throw new Error("Analysis failed");
    const data = await res.json();
    
    // Update Evaluation Bar & Label
    const evalLabel = document.getElementById('evalScoreLabel');
    const evalBarBlack = document.getElementById('evalBarBlack');
    
    if (evalLabel) evalLabel.textContent = data.eval_str;
    
    // Win prob (0 to 100%) -> black bar height is (100 - winProb)%
    if (evalBarBlack) {
      const blackHeight = Math.max(5, Math.min(95, 100 - data.win_prob));
      evalBarBlack.style.height = `${blackHeight}%`;
    }
    
    // Update Best Move
    const playBtn = document.getElementById('btnPlayBestMove');
    if (data.best_move) {
      state.bestMove = data.best_move;
      if (bestMoveSanEl) bestMoveSanEl.textContent = data.best_move.san;
      if (playBtn) playBtn.style.display = 'inline-block';
    } else {
      state.bestMove = null;
      if (bestMoveSanEl) bestMoveSanEl.textContent = "None";
      if (playBtn) playBtn.style.display = 'none';
    }
    
    // Update Lines List matching screenshot
    const linesContainer = document.getElementById('engineLinesList');
    if (linesContainer) {
      linesContainer.innerHTML = '';
      (data.lines || []).forEach(line => {
        const row = document.createElement('div');
        row.className = 'engine-line-row';
        const isNeg = line.score_str.startsWith('-');
        row.innerHTML = `
          <span class="engine-score-pill ${isNeg ? 'negative' : ''}">${line.score_str}</span>
          <span class="engine-line-text">${line.moves.join(' ')}</span>
          <span class="line-chevron">▼</span>
        `;
        linesContainer.appendChild(row);
      });
    }
    
    drawBestMoveArrow();
  } catch (err) {
    console.warn("Stockfish error:", err);
  } finally {
    state.analyzing = false;
  }
}

// ==========================================================================
// BEST MOVE ARROW DRAWING (SVG OVERLAY)
// ==========================================================================
function drawBestMoveArrow() {
  const svg = document.getElementById('boardArrowOverlay');
  if (svg) svg.innerHTML = '';
}

// ==========================================================================
// COMPUTER VISION DETECTION (NO PRELOAD ON STARTUP)
// ==========================================================================
function initVisionPlaceholder() {
  const canvas = document.getElementById('visionCanvas');
  if (!canvas) return;
  canvas.width = 416;
  canvas.height = 312;
  const ctx = canvas.getContext('2d');
  
  ctx.fillStyle = '#141311';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  
  ctx.strokeStyle = '#22201d';
  ctx.lineWidth = 1;
  const sqSize = 416 / 8;
  for (let i = 0; i <= 8; i++) {
    ctx.beginPath();
    ctx.moveTo(i * sqSize, 0);
    ctx.lineTo(i * sqSize, canvas.height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i * sqSize);
    ctx.lineTo(canvas.width, i * sqSize);
    ctx.stroke();
  }
  
  ctx.fillStyle = '#6d6962';
  ctx.font = 'bold 36px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('📷', canvas.width / 2, canvas.height / 2 - 15);
  
  ctx.fillStyle = '#9e9a93';
  ctx.font = '13px Inter, sans-serif';
  ctx.fillText('Upload a photo or choose a sample to detect', canvas.width / 2, canvas.height / 2 + 20);
  
  ctx.fillStyle = '#6d6962';
  ctx.font = '11px Inter, sans-serif';
  ctx.fillText('Supports high-res smartphone & webcam images', canvas.width / 2, canvas.height / 2 + 40);
}

async function runDetection(reCalibrateOnly = false) {
  if (!state.currentImageFile && !state.currentImageName) {
    showToast("Please choose a sample photo or upload an image first");
    return;
  }
  
  const loader = document.getElementById('visionLoading');
  if (loader) loader.classList.remove('hidden');
  
  const formData = new FormData();
  if (state.currentImageFile) {
    formData.append('file', state.currentImageFile);
  } else {
    formData.append('sample_name', state.currentImageName);
  }
  
  formData.append('multipass', state.multipass);
  formData.append('conf', state.conf);
  formData.append('imgsz', state.imgsz);
  formData.append('show_grid', state.grid);
  formData.append('display_size', state.displaySize);
  
  if (state.calibrating && state.corners) {
    formData.append('custom_corners', JSON.stringify(state.corners));
  }
  
  try {
    const res = await fetch('/api/detect', {
      method: 'POST',
      body: formData
    });
    
    if (!res.ok) throw new Error("Detection failed");
    const data = await res.json();
    
    // Draw returned overlay onto canvas
    const canvas = document.getElementById('visionCanvas');
    if (canvas) {
      const ctx = canvas.getContext('2d');
      const img = new Image();
      img.onload = () => {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        ctx.drawImage(img, 0, 0);
        renderCalibrationHandles();
      };
      img.src = data.overlay_base64;
    }
    
    // Update Stats
    const statP = document.getElementById('statPieces');
    const statW = document.getElementById('statWhite');
    const statB = document.getElementById('statBlack');
    const statS = document.getElementById('statSpeed');
    if (statP) statP.textContent = data.stats.total_pieces;
    if (statW) statW.textContent = data.stats.white_pieces;
    if (statB) statB.textContent = data.stats.black_pieces;
    if (statS) statS.textContent = `${data.stats.elapsed_ms} ms`;
    
    // Update FEN on board and reset move history to this detected position
    if (data.fen) {
      parseFen(data.fen);
      state.history = [data.fen];
      state.historyIndex = 0;
      state.pgnMoves = [];
      clearSelection();
      renderBoard();
      updateNavButtonsState();
      updateLiveMoveList();
      triggerAnalysis();
      showToast(`Detected ${data.stats.total_pieces} pieces!`);
    }
    
    state.corners = data.corners;
  } catch (err) {
    console.error("Detection error:", err);
    showToast(`Detection error: ${err.message}`);
  } finally {
    if (loader) loader.classList.add('hidden');
  }
}

// Render 4 Draggable Calibration Handles & Dynamic Polygon
function renderCalibrationHandles() {
  const layer = document.getElementById('calibrationLayer');
  const svg = document.getElementById('calibrationSvg');
  const canvas = document.getElementById('visionCanvas');
  if (!layer || !canvas) return;
  
  layer.querySelectorAll('.corner-handle, .calibration-click-indicator').forEach(el => el.remove());
  if (svg) svg.innerHTML = '';
  
  if (!state.calibrating) {
    layer.style.pointerEvents = 'none';
    canvas.style.cursor = 'default';
    return;
  }
  
  layer.style.pointerEvents = 'auto';
  
  if (state.clickCalibrationMode) {
    // 4-Point Click Mode
    canvas.style.cursor = 'crosshair';
    layer.style.cursor = 'crosshair';
    
    state.clickPoints.forEach((pt, idx) => {
      const dot = document.createElement('div');
      dot.className = 'calibration-click-indicator';
      dot.textContent = idx + 1;
      dot.style.left = `${(pt[0] / 416.0) * 100}%`;
      dot.style.top = `${(pt[1] / 416.0) * 100}%`;
      layer.appendChild(dot);
    });
    
    updateCalibrationSvg(state.clickPoints, false);
    return;
  }
  
  canvas.style.cursor = 'default';
  layer.style.cursor = 'default';
  
  const labels = ['1 (a1)', '2 (a8)', '3 (h8)', '4 (h1)'];
  
  state.corners.forEach((pt, idx) => {
    const handle = document.createElement('div');
    handle.className = 'corner-handle';
    handle.textContent = idx + 1;
    handle.title = `Corner ${labels[idx]}: Drag to adjust`;
    
    const posX = (pt[0] / 416.0) * 100;
    const posY = (pt[1] / 416.0) * 100;
    handle.style.left = `${posX}%`;
    handle.style.top = `${posY}%`;
    
    let isDragging = false;
    
    const onMouseDown = (e) => {
      isDragging = true;
      e.stopPropagation();
      e.preventDefault();
      
      const onMouseMove = (moveEvent) => {
        if (!isDragging) return;
        const rect = canvas.getBoundingClientRect();
        const clientX = moveEvent.clientX || (moveEvent.touches && moveEvent.touches[0].clientX);
        const clientY = moveEvent.clientY || (moveEvent.touches && moveEvent.touches[0].clientY);
        
        const normX = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        const normY = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
        
        state.corners[idx] = [
          Math.round(normX * 416),
          Math.round(normY * 416)
        ];
        
        handle.style.left = `${normX * 100}%`;
        handle.style.top = `${normY * 100}%`;
        
        updateCalibrationSvg(state.corners, true);
      };
      
      const onMouseUp = () => {
        isDragging = false;
        window.removeEventListener('mousemove', onMouseMove);
        window.removeEventListener('mouseup', onMouseUp);
        window.removeEventListener('touchmove', onMouseMove);
        window.removeEventListener('touchend', onMouseUp);
      };
      
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
      window.addEventListener('touchmove', onMouseMove);
      window.addEventListener('touchend', onMouseUp);
    };
    
    handle.addEventListener('mousedown', onMouseDown);
    handle.addEventListener('touchstart', onMouseDown);
    layer.appendChild(handle);
  });
  
  updateCalibrationSvg(state.corners, true);
}

// Draw dynamic polygon on the SVG layer
function updateCalibrationSvg(pts, isClosed = true) {
  const svg = document.getElementById('calibrationSvg');
  if (!svg) return;
  svg.innerHTML = '';
  
  if (!pts || pts.length === 0) return;
  
  const layer = document.getElementById('calibrationLayer');
  const w = layer.clientWidth;
  const h = layer.clientHeight;
  if (!w || !h) return;
  
  const screenPts = pts.map(p => ({
    x: (p[0] / 416.0) * w,
    y: (p[1] / 416.0) * h
  }));
  
  if (isClosed && screenPts.length === 4) {
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    const ptsStr = screenPts.map(p => `${p.x},${p.y}`).join(' ');
    poly.setAttribute('points', ptsStr);
    poly.setAttribute('fill', 'rgba(241, 196, 15, 0.16)');
    poly.setAttribute('stroke', '#f1c40f');
    poly.setAttribute('stroke-width', '2.5');
    poly.setAttribute('stroke-dasharray', '6 3');
    svg.appendChild(poly);
  } else {
    for (let i = 0; i < screenPts.length - 1; i++) {
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', screenPts[i].x);
      line.setAttribute('y1', screenPts[i].y);
      line.setAttribute('x2', screenPts[i + 1].x);
      line.setAttribute('y2', screenPts[i + 1].y);
      line.setAttribute('stroke', '#2ecc71');
      line.setAttribute('stroke-width', '2.5');
      svg.appendChild(line);
    }
  }
}

// ==========================================================================
// EVENT LISTENERS & HOTKEYS
// ==========================================================================
function initEventListeners() {
  // Studio Tab Switching (Analysis / Vision & Upload / Setup Position)
  document.querySelectorAll('.studio-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.dataset.tab;
      document.querySelectorAll('.studio-tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      
      btn.classList.add('active');
      const pane = document.getElementById(targetTab);
      if (pane) pane.classList.add('active');
      
      if (targetTab === 'tabVision') {
        renderCalibrationHandles();
      }
    });
  });
  
  // Jump to Setup Tab from Analysis "Custom Position"
  const jumpBtn = document.getElementById('btnJumpToSetup');
  if (jumpBtn) {
    jumpBtn.addEventListener('click', () => {
      document.getElementById('tabBtnSetup').click();
    });
  }
  
  // Toggle Engine Analysis Switch
  const toggleEngine = document.getElementById('toggleEngineLive');
  if (toggleEngine) {
    toggleEngine.addEventListener('change', (e) => {
      state.engineEnabled = e.target.checked;
      if (state.engineEnabled) {
        triggerAnalysis();
      } else {
        const bestMoveSanEl = document.getElementById('bestMoveSan');
        if (bestMoveSanEl) bestMoveSanEl.textContent = "Paused";
        const svg = document.getElementById('boardArrowOverlay');
        if (svg) svg.innerHTML = '';
      }
    });
  }

  // Navigation Buttons
  document.getElementById('btnNavStart').addEventListener('click', () => goToMoveIndex(0));
  document.getElementById('btnNavPrev').addEventListener('click', () => goToMoveIndex(state.historyIndex - 1));
  document.getElementById('btnNavNext').addEventListener('click', () => goToMoveIndex(state.historyIndex + 1));
  document.getElementById('btnNavEnd').addEventListener('click', () => goToMoveIndex(state.history.length - 1));

  // Navbar External Links (Lichess & Chess.com live position open)
  const lichessLink = document.getElementById('navLinkLichess');
  if (lichessLink) {
    lichessLink.addEventListener('click', (e) => {
      e.preventDefault();
      const fen = (state.fen || generateFen()).trim();
      const lichessFen = fen.replace(/\s+/g, '_');
      window.open(`https://lichess.org/analysis/${lichessFen}`, '_blank', 'noopener,noreferrer');
    });
  }

  const chesscomLink = document.getElementById('navLinkChesscom');
  if (chesscomLink) {
    chesscomLink.addEventListener('click', (e) => {
      e.preventDefault();
      const fen = (state.fen || generateFen()).trim();
      window.open(`https://www.chess.com/analysis?fen=${encodeURIComponent(fen)}`, '_blank', 'noopener,noreferrer');
    });
  }

  // Load PGN button in Section 3 ("Setup Board")
  const btnLoadPgn = document.getElementById('btnLoadPgn');
  if (btnLoadPgn) {
    btnLoadPgn.addEventListener('click', async () => {
      const pgnText = document.getElementById('pgnTextarea').value.trim();
      if (!pgnText) {
        showToast("Please paste a PGN string first");
        return;
      }
      try {
        btnLoadPgn.textContent = "Loading...";
        const res = await fetch('/api/load-pgn', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pgn: pgnText })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Invalid PGN");
        
        state.history = data.fens;
        state.pgnMoves = data.moves;
        state.historyIndex = data.fens.length - 1; // jump to final move
        
        parseFen(data.final_fen);
        clearSelection();
        renderBoard();
        updateNavButtonsState();
        updateLiveMoveList();
        triggerAnalysis();
        
        showToast(`Loaded ${data.moves.length} moves from PGN!`);
        document.getElementById('tabBtnAnalysis').click();
      } catch (err) {
        console.error("PGN load error:", err);
        showToast(`PGN Error: ${err.message}`);
      } finally {
        btnLoadPgn.textContent = "Load PGN & Play Moves";
      }
    });
  }

  // Load Custom FEN button in Section 3 ("Setup Board")
  const btnLoadFenSetup = document.getElementById('btnLoadFenSetup');
  if (btnLoadFenSetup) {
    btnLoadFenSetup.addEventListener('click', () => {
      const fenText = document.getElementById('fenInputSetup').value.trim();
      if (!fenText) {
        showToast("Please enter a custom FEN string first");
        return;
      }
      parseFen(fenText);
      state.history = [fenText];
      state.historyIndex = 0;
      state.pgnMoves = [];
      clearSelection();
      renderBoard();
      updateNavButtonsState();
      updateLiveMoveList();
      triggerAnalysis();
      showToast("Custom FEN position loaded!");
      document.getElementById('tabBtnAnalysis').click();
    });
  }

  // Sample Image Picker (only loads when user actually selects an option)
  const sampleSelect = document.getElementById('sampleSelect');
  if (sampleSelect) {
    sampleSelect.addEventListener('change', (e) => {
      if (e.target.value) {
        state.currentImageName = e.target.value;
        state.currentImageFile = null;
        runDetection();
      }
    });
  }
  
  // File Upload & Drag-and-Drop
  const dropZone = document.getElementById('detectionViewerCard') || document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  
  if (dropZone) {
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
      dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileUpload(e.dataTransfer.files[0]);
      }
    });
  }
  
  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFileUpload(e.target.files[0]);
      }
    });
  }
  
  // Pipeline Toolbar Buttons
  document.getElementById('btnToggleMultipass').addEventListener('click', () => {
    state.multipass = !state.multipass;
    document.getElementById('btnToggleMultipass').classList.toggle('active', state.multipass);
    if (state.currentImageFile || state.currentImageName) runDetection();
  });
  
  document.getElementById('btnToggleGrid').addEventListener('click', () => {
    state.grid = !state.grid;
    document.getElementById('btnToggleGrid').classList.toggle('active', state.grid);
    if (state.currentImageFile || state.currentImageName) runDetection();
  });
  
  document.getElementById('btnToggleInference').addEventListener('click', () => {
    state.imgsz = state.imgsz === 416 ? 640 : 416;
    document.getElementById('lblInference').textContent = `${state.imgsz}`;
    document.getElementById('btnToggleInference').classList.toggle('active', state.imgsz === 640);
    if (state.currentImageFile || state.currentImageName) runDetection();
  });
  
  document.getElementById('btnCalibrateCorners').addEventListener('click', () => {
    state.calibrating = !state.calibrating;
    state.clickCalibrationMode = false;
    document.getElementById('btnCalibrateCorners').classList.toggle('active', state.calibrating);
    document.getElementById('cornerBanner').classList.toggle('visible', state.calibrating);
    document.getElementById('cornerBannerText').textContent = "🎯 Drag 4 yellow handles or click the 4 corners: 1(a1), 2(a8), 3(h8), 4(h1)";
    renderCalibrationHandles();
  });
  
  // Click 4 Points Mode Button
  document.getElementById('clickModeBtn').addEventListener('click', () => {
    state.clickCalibrationMode = true;
    state.clickPoints = [];
    document.getElementById('cornerBannerText').textContent = "Click Corner 1/4: Top-Left (a1)";
    renderCalibrationHandles();
  });
  
  // Layer Click Handler for Click Mode
  const calLayer = document.getElementById('calibrationLayer');
  if (calLayer) {
    calLayer.addEventListener('click', (e) => {
      if (!state.calibrating || !state.clickCalibrationMode) return;
      if (e.target.classList.contains('corner-handle')) return;
      
      const canvas = document.getElementById('visionCanvas');
      const rect = canvas.getBoundingClientRect();
      const normX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const normY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      
      const x_416 = Math.round(normX * 416);
      const y_416 = Math.round(normY * 416);
      
      state.clickPoints.push([x_416, y_416]);
      
      const bannerText = document.getElementById('cornerBannerText');
      const labels = ['1: Top-Left (a1)', '2: Top-Right (a8)', '3: Bottom-Right (h8)', '4: Bottom-Left (h1)'];
      
      if (state.clickPoints.length < 4) {
        bannerText.textContent = `Click Corner ${state.clickPoints.length + 1}/4: ${labels[state.clickPoints.length]}`;
        renderCalibrationHandles();
      } else {
        state.corners = [...state.clickPoints];
        state.clickCalibrationMode = false;
        bannerText.textContent = "✅ 4 corners set! Adjust handles or click 'Apply Corners'.";
        renderCalibrationHandles();
        showToast("4 corners set! Click 'Apply Corners'");
      }
    });
  }
  
  document.getElementById('btnResetCorners').addEventListener('click', async () => {
    try {
      state.calibrating = false;
      state.clickCalibrationMode = false;
      document.getElementById('btnCalibrateCorners').classList.remove('active');
      document.getElementById('cornerBanner').classList.remove('visible');
      renderCalibrationHandles();
      
      // Reset corners on server
      await fetch('/api/calibrate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_name: state.currentImageName || "default",
          corners: [[89, 30], [329, 39], [377, 372], [42, 370]]
        })
      });
      if (state.currentImageFile || state.currentImageName) runDetection();
      showToast("Corners reset to default!");
    } catch (e) {
      console.error(e);
    }
  });
  
  document.getElementById('saveCornersBtn').addEventListener('click', async () => {
    try {
      await fetch('/api/calibrate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_name: state.currentImageName || "default",
          corners: state.corners
        })
      });
      state.calibrating = false;
      state.clickCalibrationMode = false;
      document.getElementById('btnCalibrateCorners').classList.remove('active');
      document.getElementById('cornerBanner').classList.remove('visible');
      renderCalibrationHandles();
      if (state.currentImageFile || state.currentImageName) runDetection();
      showToast("Corners saved & position updated!");
    } catch (e) {
      console.error(e);
    }
  });
  
  document.getElementById('cancelCornersBtn').addEventListener('click', () => {
    state.calibrating = false;
    state.clickCalibrationMode = false;
    document.getElementById('btnCalibrateCorners').classList.remove('active');
    document.getElementById('cornerBanner').classList.remove('visible');
    renderCalibrationHandles();
  });
  
  document.getElementById('btnZoomIn').addEventListener('click', () => {
    state.displaySize = Math.min(1024, state.displaySize + 100);
    document.getElementById('zoomLevelText').textContent = `${state.displaySize}px`;
    if (state.currentImageFile || state.currentImageName) runDetection();
  });
  
  document.getElementById('btnZoomOut').addEventListener('click', () => {
    state.displaySize = Math.max(416, state.displaySize - 100);
    document.getElementById('zoomLevelText').textContent = `${state.displaySize}px`;
    if (state.currentImageFile || state.currentImageName) runDetection();
  });
  
  document.getElementById('confSlider').addEventListener('input', (e) => {
    state.conf = parseFloat(e.target.value);
    document.getElementById('confVal').textContent = state.conf.toFixed(2);
  });
  
  document.getElementById('reDetectBtn').addEventListener('click', () => runDetection());
  
  // Board Setup Controls in Section 3
  document.getElementById('sideToMoveSelect').addEventListener('change', (e) => {
    state.turn = e.target.value;
    const newFen = generateFen();
    state.history = [newFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
  });
  
  document.getElementById('btnFlipTurn').addEventListener('click', () => {
    state.turn = state.turn === 'w' ? 'b' : 'w';
    document.getElementById('sideToMoveSelect').value = state.turn;
    const newFen = generateFen();
    state.history = [newFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
  });
  
  document.getElementById('btnResetInitial').addEventListener('click', () => {
    const startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    parseFen(startFen);
    state.history = [startFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    clearSelection();
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
    showToast("Starting board reset!");
  });
  
  document.getElementById('btnClearBoard').addEventListener('click', () => {
    const emptyFen = "8/8/8/8/8/8/8/8 w - - 0 1";
    parseFen(emptyFen);
    state.history = [emptyFen];
    state.historyIndex = 0;
    state.pgnMoves = [];
    clearSelection();
    renderBoard();
    updateNavButtonsState();
    updateLiveMoveList();
    triggerAnalysis();
    showToast("Board cleared!");
  });
  
  // Action Buttons matching screenshot
  const btnActionNew = document.getElementById('btnActionNew');
  if (btnActionNew) {
    btnActionNew.addEventListener('click', () => {
      const startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
      parseFen(startFen);
      state.history = [startFen];
      state.historyIndex = 0;
      state.pgnMoves = [];
      clearSelection();
      renderBoard();
      updateNavButtonsState();
      updateLiveMoveList();
      triggerAnalysis();
      showToast("New Game / Starting Board");
    });
  }
  
  const btnActionSave = document.getElementById('btnActionSave');
  if (btnActionSave) {
    btnActionSave.addEventListener('click', () => {
      const fen = generateFen();
      navigator.clipboard.writeText(fen);
      showToast("Position FEN copied to clipboard!");
    });
  }
  
  const btnActionReview = document.getElementById('btnActionReview');
  if (btnActionReview) {
    btnActionReview.addEventListener('click', () => {
      runStockfishAnalysis();
      showToast("Stockfish Analysis Refreshed");
    });
  }
  
  // Castling Checkboxes in Section 3
  ['castlingWK', 'castlingWQ', 'castlingBK', 'castlingBQ'].forEach(id => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('change', () => {
        state.castling.K = document.getElementById('castlingWK').checked;
        state.castling.Q = document.getElementById('castlingWQ').checked;
        state.castling.k = document.getElementById('castlingBK').checked;
        state.castling.q = document.getElementById('castlingBQ').checked;
        const newFen = generateFen();
        state.history = [newFen];
        state.historyIndex = 0;
        state.pgnMoves = [];
        renderBoard();
        updateNavButtonsState();
        updateLiveMoveList();
        triggerAnalysis();
      });
    }
  });
  
  // FEN Quick Copy in Section 1
  const btnCopy = document.getElementById('btnCopyFen');
  if (btnCopy) {
    btnCopy.addEventListener('click', () => {
      const fen = generateFen();
      navigator.clipboard.writeText(fen);
      showToast("FEN copied to clipboard!");
    });
  }
  
  // Play Best Move
  const playBestBtn = document.getElementById('btnPlayBestMove');
  if (playBestBtn) {
    playBestBtn.addEventListener('click', async () => {
      if (state.bestMove) {
        await executeMove(state.bestMove.from_sq, state.bestMove.to_sq);
      }
    });
  }
}

function handleFileUpload(file) {
  state.currentImageFile = file;
  state.currentImageName = file.name;
  const sampleSel = document.getElementById('sampleSelect');
  if (sampleSel) sampleSel.value = '';
  runDetection();
  showToast(`Uploaded: ${file.name}`);
}

function updateExternalLinks() {
  const fen = (state.fen || generateFen()).trim();
  const lichessFen = fen.replace(/\s+/g, '_');
  const encodedFen = encodeURIComponent(fen);
  const lichessLink = document.getElementById('navLinkLichess');
  const chesscomLink = document.getElementById('navLinkChesscom');
  if (lichessLink) {
    lichessLink.href = `https://lichess.org/analysis/${lichessFen}`;
  }
  if (chesscomLink) {
    chesscomLink.href = `https://www.chess.com/analysis?fen=${encodedFen}`;
  }
}

function initHotkeys() {
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    
    const key = e.key.toLowerCase();
    if (key === 'm') {
      const btn = document.getElementById('btnToggleMultipass');
      if (btn) btn.click();
    } else if (key === 'g') {
      const btn = document.getElementById('btnToggleGrid');
      if (btn) btn.click();
    } else if (key === 'i') {
      const btn = document.getElementById('btnToggleInference');
      if (btn) btn.click();
    } else if (key === 'c') {
      const btn = document.getElementById('btnCalibrateCorners');
      if (btn) btn.click();
    } else if (key === 'r') {
      const btn = document.getElementById('btnResetCorners');
      if (btn) btn.click();
    } else if (key === '+' || key === '=') {
      const btn = document.getElementById('btnZoomIn');
      if (btn) btn.click();
    } else if (key === '-' || key === '_') {
      const btn = document.getElementById('btnZoomOut');
      if (btn) btn.click();
    } else if (e.key === 'ArrowLeft') {
      const btn = document.getElementById('btnNavPrev');
      if (btn && !btn.disabled) btn.click();
    } else if (e.key === 'ArrowRight') {
      const btn = document.getElementById('btnNavNext');
      if (btn && !btn.disabled) btn.click();
    } else if (e.key === 'Home') {
      const btn = document.getElementById('btnNavStart');
      if (btn && !btn.disabled) btn.click();
    } else if (e.key === 'End') {
      const btn = document.getElementById('btnNavEnd');
      if (btn && !btn.disabled) btn.click();
    }
  });
}

function showToast(message) {
  const toast = document.getElementById('toastNotification');
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), 2500);
}
