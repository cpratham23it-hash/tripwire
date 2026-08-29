"""
Fine-tunes a fresh YOLOv8n on the Gun/Knife dataset.

IMPORTANT: this trains a SEPARATE model from your main person-detection
one. It will NOT know what a "person" is — only Gun and Knife. That's
intentional: Tripwire runs this alongside your original model, not
instead of it, so loitering/crowd/zone detection keeps working exactly
as before. See camera_manager.py for how the two get combined.

Usage:
    python train_weapon_model.py

CPU training is slow. 15-20 epochs on ~5.7k images will likely take
1-3+ hours on a laptop CPU. Let it run in the background — you can keep
using/testing the rest of the app while it trains, since this is a
completely separate process from app.py.
"""

from ultralytics import YOLO

# Point this at the data.yaml inside whatever folder download_weapon_dataset.py printed.
DATA_YAML_PATH = "Weapon-Detect-1/data.yaml"

if __name__ == "__main__":
    # Start from the pretrained nano weights (transfer learning) rather
    # than random weights — trains faster and needs far fewer images.
    model = YOLO("yolov8n.pt")

    model.train(
        data=DATA_YAML_PATH,
        epochs=20,
        imgsz=416,       # smaller than the usual 640 — meaningfully faster on CPU, still fine for two simple classes
        batch=8,
        device="cpu",    # change to "mps" if you're on Apple Silicon
        patience=5,       # stop early if it stops improving, saves time
        project="weapon_training",
        name="run1",
    )

    print("\nDone. Your fine-tuned weights are at:")
    print("  weapon_training/run1/weights/best.pt")
    print("\nCopy that file into your tripwire-backend folder, then point")
    print("config.py's WEAPON_MODEL_PATH at it.")