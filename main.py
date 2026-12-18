#!/usr/bin/env python3
"""Filament finder — точка входа."""
import sys


def _check_deps():
    missing = []
    for name in ("numpy", "scipy", "tifffile", "PIL", "tkinter"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        print("Не хватает пакетов:", ", ".join(missing))
        print("Поставьте: pip install numpy scipy tifffile pillow")
        sys.exit(1)


def main():
    _check_deps()
    import tkinter as tk
    from filament.ui import App

    root = tk.Tk()
    root.geometry("1600x900")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()