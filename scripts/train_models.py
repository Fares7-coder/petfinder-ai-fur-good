"""CLI: python scripts/train_models.py  (uses real data if in data/real/, else synthetic)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from furgood.train import train_all

if __name__ == "__main__":
    print("Training FurGood models...")
    train_all()
    print("Done. Models + metrics in models/")
