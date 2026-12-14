"""
Fine-tuning script for YOLOv8 on the merged Chess-Vision dataset.
Starts from existing trained weights (models/best_v1.pt) and fine-tunes for 30 epochs.
"""

import os
import shutil
import glob
from ultralytics import YOLO

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    best_v1 = os.path.join(model_dir, "best_v1.pt")
    best_target = os.path.join(model_dir, "best.pt")
    best2_target = os.path.join(model_dir, "best2.pt")
    best3_target = os.path.join(model_dir, "best3.pt")
    yaml_path = os.path.join(base_dir, "dataset", "data.yaml")

    # Fine-tune directly from clean original baseline weights (best_v1.pt / best.pt)
    # This prevents the cumulative 90-epoch drift that occurred when stacking on best2
    if os.path.exists(best_v1):
        weights_to_load = best_v1
    elif os.path.exists(best_target):
        weights_to_load = best_target
    else:
        weights_to_load = "yolov8n.pt"

    print(f"Loading weights from: {weights_to_load}")
    model = YOLO(weights_to_load)

    # Fine-tune model for 40 epochs on merged dataset (294 images)
    print(f"\nStarting fine-tuning on dataset: {yaml_path}")
    print("Epochs: 40 | Image size: 416\n")
    results = model.train(
        data=yaml_path,
        epochs=40,
        imgsz=416,
        project=os.path.join(base_dir, "runs", "detect"),
        name="finetune_v3_from_v1",
        exist_ok=True
    )

    # Locate the newly trained weights
    new_best = os.path.join(base_dir, "runs", "detect", "finetune_v3_from_v1", "weights", "best.pt")
    if os.path.exists(new_best):
        shutil.copy(new_best, best3_target)
        print("\n" + "="*60)
        print("[SUCCESS] Fine-tuning finished!")
        print(f"  - New fine-tuned model: {best3_target}")
        print(f"  - Previous model kept:  {best2_target} (untouched)")
        print("="*60)
    else:
        print("\nTraining completed. Check runs/detect/finetune_v3/weights/ for output weights.")

if __name__ == '__main__':
    main()
