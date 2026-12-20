#!/usr/bin/env python3
"""Filament finder — точка входа (в корне проекта)."""
import sys
from pathlib import Path

# `engine.py` делает `from model import ...` — поэтому src/ должен быть
# в sys.path. При запуске main.py из корня проекта src/ сам не попадёт.
_SRC = Path(__file__).resolve().parent / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _check_deps():
    missing = []
    for name in ("numpy", "scipy", "tifffile", "PIL", "tkinter",
                 "torch", "skimage"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        print("Не хватает пакетов:", ", ".join(missing))
        print("Поставьте: pip install numpy scipy tifffile pillow "
              "torch scikit-image")
        sys.exit(1)


def main():
    _check_deps()
    import tkinter as tk
    from src.filaments.ui import App

    root = tk.Tk()
    root.geometry("1600x900")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()