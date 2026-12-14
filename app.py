#!/usr/bin/env python3
"""
Launcher script for Chess Vision & Analysis Studio.
Run with: python app.py
"""

import sys
import os
import webbrowser
import time
import uvicorn

def main():
    print("=" * 65)
    print("       CHESS VISION & ANALYSIS STUDIO - WEB FRONTEND        ")
    print("=" * 65)
    print(" • Computer Vision: YOLOv8 Fine-Tuned (best3.pt, 98.2% mAP)")
    print(" • Chess Analysis Engine: Stockfish 17 (Universal x86-64)")
    print(" • Interactive Chess.com Analysis Studio with Piece Setup Palette")
    print(" • Real-time 4-Corner Draggable Calibration & Multi-Pass Zoom")
    print("-" * 65)
    
    url = "http://127.0.0.1:8000"
    print(f"\n🚀 Launching server at: {url}")
    print("👉 Open the URL in your browser if it doesn't open automatically.")
    print("💡 Press Ctrl+C in this terminal to shut down the server.\n")
    print("=" * 65)
    
    # Attempt to open browser after short delay
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    import threading
    threading.Thread(target=open_browser, daemon=True).start()
    
    uvicorn.run("server:app", host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    main()
