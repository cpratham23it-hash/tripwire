"""
Resumes an interrupted training run from its last checkpoint —
continues the SAME run (same epoch target, same optimizer state),
doesn't start over from scratch.

IMPORTANT: run this from a standalone terminal window (cmd or
PowerShell opened directly from the Start menu), NOT from inside VS
Code's built-in terminal. VS Code's terminal is a child process of VS
Code itself — if VS Code closes or crashes, it kills the terminal (and
your training) with it. A standalone terminal window survives that.

Usage (from a standalone terminal, in the D:\\madhu new folder):
    python resume_weapon_training.py
"""

from ultralytics import YOLO

# Point this at whichever run folder has your checkpoint.
# Check weapon_training/ for the exact folder name (e.g. run12).
LAST_CHECKPOINT = "weapon_training/run12/weights/last.pt"

if __name__ == "__main__":
    model = YOLO(LAST_CHECKPOINT)
    model.train(resume=True)

    print("\nDone. Updated weights are at the same path as before:")
    print(f"  {LAST_CHECKPOINT.replace('last.pt', 'best.pt')}")
    print("\nCopy that file to your tripwire-backend folder as weapon_best.pt")
    print("(overwriting the earlier epoch-1 checkpoint) once you're happy with it.")