from pathlib import Path
import sys


def add_src():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
