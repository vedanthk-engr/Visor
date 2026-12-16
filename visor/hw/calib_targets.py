"""Calibration target definitions shared by the printables, the simulated boards and the calibration routines.

Checkerboard: 9 x 6 inner corners, 20 mm squares (10 x 7 squares), 10 mm white border.
ArUco table board: DICT_4X4_50 GridBoard 4 x 3, 40 mm markers, 12 mm gaps, 8 mm white border.
Board frames: origin at the board centre, x along the long side, y along the short side, z out of the printed face.
"""
from __future__ import annotations

import cv2
import numpy as np

CHECKER = dict(inner=(9, 6), square_m=0.020, border_m=0.010)
CHECKER["size_mm"] = (1000 * (CHECKER["square_m"] * (CHECKER["inner"][0] + 1) + 2 * CHECKER["border_m"]),
                      1000 * (CHECKER["square_m"] * (CHECKER["inner"][1] + 1) + 2 * CHECKER["border_m"]))
ARUCO = dict(grid=(4, 3), marker_m=0.040, sep_m=0.012, border_m=0.008, dict=cv2.aruco.DICT_4X4_50)
ARUCO["size_mm"] = (1000 * (ARUCO["grid"][0] * ARUCO["marker_m"] + (ARUCO["grid"][0] - 1) * ARUCO["sep_m"] + 2 * ARUCO["border_m"]),
                    1000 * (ARUCO["grid"][1] * ARUCO["marker_m"] + (ARUCO["grid"][1] - 1) * ARUCO["sep_m"] + 2 * ARUCO["border_m"]))
MARKER_DIAM_M = 0.020


def checker_image(px_per_mm: float = 8) -> np.ndarray:
    W, H = (int(round(s * px_per_mm)) for s in CHECKER["size_mm"])
    img = np.full((H, W), 255, np.uint8)
    sq = CHECKER["square_m"] * 1000 * px_per_mm
    b = CHECKER["border_m"] * 1000 * px_per_mm
    nx, ny = CHECKER["inner"][0] + 1, CHECKER["inner"][1] + 1
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                x0, y0 = int(round(b + i * sq)), int(round(b + j * sq))
                img[y0:int(round(b + (j + 1) * sq)), x0:int(round(b + (i + 1) * sq))] = 0
    return img


def checker_object_points() -> np.ndarray:
    """Inner corners in the board frame (m), row-major as cv2.findChessboardCorners returns them (z = 0)."""
    nx, ny = CHECKER["inner"]
    s = CHECKER["square_m"]
    xs = (np.arange(nx) - (nx - 1) / 2) * s
    ys = (np.arange(ny) - (ny - 1) / 2) * s
    return np.array([[x, -y, 0.0] for y in ys for x in xs], np.float32)   # image rows go down = board -y


def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(ARUCO["dict"])


def aruco_board() -> "cv2.aruco.GridBoard":
    return cv2.aruco.GridBoard(ARUCO["grid"], ARUCO["marker_m"], ARUCO["sep_m"], aruco_dictionary())


def aruco_image(px_per_mm: float = 8) -> np.ndarray:
    W, H = (int(round(s * px_per_mm)) for s in ARUCO["size_mm"])
    b = int(round(ARUCO["border_m"] * 1000 * px_per_mm))
    return aruco_board().generateImage((W, H), marginSize=b, borderBits=1)


def aruco_board_offset() -> np.ndarray:
    """OpenCV GridBoard object points have their origin at the top-left marker corner with y pointing down the
    image... (cv2 >= 4.7: origin bottom-left, y up). This returns the translation from the cv2 board origin to the
    board centre in cv2 board coordinates, computed from the board's own object points."""
    pts = np.concatenate([np.asarray(p, float).reshape(-1, 3) for p in aruco_board().getObjPoints()])
    return (pts.min(0) + pts.max(0)) / 2
