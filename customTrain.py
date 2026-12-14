"""
Chess-Vision: Custom Training Script
Trains a YOLOv8 model exclusively on the user's home dataset (v2).
Saves the resulting best checkpoint to models/custom.pt.
"""

import os
import sys
import shutil
import argparse
from ultralytics import YOLO

def train_custom(model_type="yolov8n.pt", epochs=50, imgsz=416, batch=8):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.join(base_dir, "v2")
    yaml_path = os.path.join(v2_dir, "data.yaml")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    custom_target = os.path.join(model_dir, "custom.pt")

    if not os.path.exists(yaml_path):
        print(f"Error: Dataset yaml not found at: {yaml_path}")
        sys.exit(1)

    print("=" * 60)
    print("CHESS-VISION: CUSTOM DATASET TRAINING (v2)")
    print("=" * 60)
    print(f"  Architecture:  {model_type}")
    print(f"  Dataset:       {yaml_path}")
    print(f"  Epochs:        {epochs}")
    print(f"  Image Size:    {imgsz}")
    print(f"  Target Output: {custom_target}")
    print("=" * 60)

    # Initialize model
    print(f"\nInitializing {model_type}...")
    model = YOLO(model_type)

    # Train exclusively on v2 dataset
    project_dir = os.path.join(base_dir, "runs", "detect")
    run_name = "custom_v2"
    
    print("\nStarting training...\n")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project_dir,
        name=run_name,
        exist_ok=True
    )

    # Copy best weights to models/custom.pt
    new_best = os.path.join(project_dir, run_name, "weights", "best.pt")
    if os.path.exists(new_best):
        shutil.copy(new_best, custom_target)
        print("\n" + "=" * 60)
        print("[SUCCESS] Custom model training finished!")
        print(f"  -> Model saved to: {custom_target}")
        print("=" * 60)
        print(f"\nTo test this custom model on any image, run:")
        print(f"  python3 main.py test_images/test4.png --model models/custom.pt\n")
    else:
        print(f"\nTraining completed. Weights saved at: {os.path.join(project_dir, run_name, 'weights')}")

def main():
    parser = argparse.ArgumentParser(description="Train custom YOLO model exclusively on v2 dataset")
    parser.add_argument("--model", default="yolov8n.pt", choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
                        help="YOLO model architecture: yolov8n.pt (recommended for CPU/small dataset) or yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=416,
                        help="Image input size (default: 416)")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size (default: 8)")
    args = parser.parse_args()

    train_custom(model_type=args.model, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)

if __name__ == "__main__":
    main()
