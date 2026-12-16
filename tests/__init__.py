"""Checks that run anywhere: no camera, no GPU, no board, nothing to install.

    python3 -m unittest             from the repository's top folder

Each file checks one module of src/, with stand-ins for the hardware and
for the models. What needs the real board is checked by
scripts/check_board.py instead.
"""

import sys
import types

try:
    import cv2  # noqa: F401
except ImportError:
    # vlm.py imports OpenCV when it is loaded; nothing checked here calls it
    sys.modules["cv2"] = types.ModuleType("cv2")
