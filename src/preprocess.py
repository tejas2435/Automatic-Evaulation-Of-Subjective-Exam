"""Handwriting-preserving image preprocessing for mobile/scanned answer sheets.

Features:
- Upscaling for low-resolution mobile captures (preserving thin pen strokes)
- Multi-color highlighter suppression (yellow/green/pink/orange) via channel selection
- Flat-field illumination normalization + CLAHE contrast enhancement
- 1.2x canvas-expanded HoughLines deskewing
- Tilt-tolerant, stroke-preserving horizontal ruled-line removal
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    """Processed page images and quality diagnostics."""

    deskewed_bgr: np.ndarray
    dehighlighted_gray: np.ndarray
    enhanced_gray: np.ndarray
    clean_ocr_gray: np.ndarray
    binary_inv: np.ndarray
    clean_binary: np.ndarray
    scale_factor: float
    skew_angle_deg: float
    laplacian_var: float
    contrast_range: float
    low_quality: bool
    flags: list[str] = field(default_factory=list)


def upscale_low_res(image: np.ndarray, min_width: int = 1000) -> tuple[np.ndarray, float]:
    """Upscale low-resolution photos so thin handwritten strokes survive binarization."""
    _, w = image.shape[:2]
    if w >= min_width or w <= 0:
        return image, 1.0
    scale = min(2.5, float(min_width) / float(w))
    new_w = int(round(w * scale))
    new_h = int(round(image.shape[0] * scale))
    upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return upscaled, scale


def expand_canvas(image: np.ndarray, scale: float = 1.15) -> np.ndarray:
    """Pad canvas symmetrically before affine deskew rotation."""
    h, w = image.shape[:2]
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))
    pad_top = max(0, (new_h - h) // 2)
    pad_bottom = max(0, new_h - h - pad_top)
    pad_left = max(0, (new_w - w) // 2)
    pad_right = max(0, new_w - w - pad_left)
    border_val = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.copyMakeBorder(
        image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )


def suppress_highlighter_to_gray(bgr: np.ndarray) -> np.ndarray:
    """Suppress colored highlighter while preserving underlying dark pen strokes."""
    if bgr.ndim != 3:
        return bgr
    b_ch, g_ch, r_ch = cv2.split(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    sat_bright = (s_ch >= 45) & (v_ch >= 115)
    yellow_orange = sat_bright & (h_ch >= 12) & (h_ch <= 45)
    green = sat_bright & (h_ch > 45) & (h_ch <= 85)
    pink_red = sat_bright & ((h_ch >= 135) | (h_ch < 12))

    out = gray.copy()
    out = np.where(yellow_orange, r_ch, out)
    out = np.where(green, g_ch, out)
    out = np.where(pink_red, np.maximum(r_ch, b_ch), out)
    return out


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Correct uneven shadows via morphological background estimation + CLAHE."""
    k = max(25, (min(gray.shape[:2]) // 20) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    background = np.maximum(background, 1)
    norm = np.clip((gray.astype(np.float32) / background.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate dominant near-horizontal skew angle (degrees) via HoughLines."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_votes = max(80, gray.shape[1] // 4)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, min_votes)
    if lines is None:
        return 0.0

    angles: list[float] = []
    for line in lines[:, 0, :]:
        theta = float(line[1])
        deg = float(np.degrees(theta) - 90.0)
        if -15.0 <= deg <= 15.0:
            angles.append(deg)

    return float(np.median(angles)) if angles else 0.0


def deskew_image(image: np.ndarray, pad_scale: float = 1.15) -> tuple[np.ndarray, float]:
    """Pad canvas, estimate skew angle, and warp cleanly."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    angle = estimate_skew_angle(gray)
    padded = expand_canvas(image, scale=pad_scale)
    if abs(angle) < 0.15:
        return padded, 0.0

    ph, pw = padded.shape[:2]
    matrix = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
    border_val = (255, 255, 255) if padded.ndim == 3 else 255
    rotated = cv2.warpAffine(
        padded,
        matrix,
        (pw, ph),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return rotated, angle


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    """Binarize normalized grayscale image (foreground ink = 255)."""
    block_size = max(21, (min(gray.shape[:2]) // 35) | 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block_size,
        C=14,
    )


def remove_ruled_lines(binary_inv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove horizontal ruled lines while keeping crossing handwritten strokes intact.

    Returns (cleaned_binary_inv, removed_line_mask).
    """
    _, w = binary_inv.shape[:2]
    kernel_len = max(45, w // 7)
    dilated_v = cv2.dilate(binary_inv, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    long_runs = cv2.morphologyEx(
        dilated_v,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1)),
        iterations=1,
    )
    line_band = cv2.dilate(long_runs, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)

    candidate = (binary_inv > 0) & (line_band > 0)
    above = np.roll(binary_inv, 4, axis=0) > 0
    below = np.roll(binary_inv, -4, axis=0) > 0
    crossing = candidate & (above | below)

    removed_mask = (candidate & ~crossing).astype(np.uint8) * 255
    cleaned = binary_inv.copy()
    cleaned[candidate & ~crossing] = 0
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    return cleaned, removed_mask


def build_clean_ocr_gray(enhanced_gray: np.ndarray, removed_line_mask: np.ndarray) -> np.ndarray:
    """Create a smooth grayscale image with highlighter & ruled lines cleanly erased."""
    out = enhanced_gray.copy()
    if np.any(removed_line_mask > 0):
        # Lift removed ruled-line pixels to clean paper white while preserving pen ink.
        dilated_mask = cv2.dilate(
            removed_line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)), iterations=1
        )
        out[dilated_mask > 0] = 248
    return out


def preprocess_page(
    image_or_path: Union[str, Path, np.ndarray],
    min_width: int = 1000,
    laplacian_threshold: float = 40.0,
) -> PreprocessResult:
    """Run full handwriting-preserving preprocessing on a scanned/photographed sheet."""
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_or_path}")
    else:
        img = image_or_path.copy()

    upscaled, scale_factor = upscale_low_res(img, min_width=min_width)
    deskewed, angle = deskew_image(upscaled, pad_scale=1.15)
    dehl_gray = suppress_highlighter_to_gray(deskewed)
    enhanced_gray = normalize_illumination(dehl_gray)

    lap_var = float(cv2.Laplacian(enhanced_gray, cv2.CV_64F).var())
    p5, p95 = np.percentile(enhanced_gray, [5, 95])
    contrast_range = float(p95 - p5)
    low_quality = (lap_var < laplacian_threshold) or (contrast_range < 35.0)

    binary_inv = adaptive_binarize(enhanced_gray)
    binary_no_lines, removed_mask = remove_ruled_lines(binary_inv)
    clean_ocr_gray = build_clean_ocr_gray(enhanced_gray, removed_mask)
    clean_binary = cv2.bitwise_not(binary_no_lines)

    flags: list[str] = ["LOW_QUALITY_SCAN"] if low_quality else []
    return PreprocessResult(
        deskewed_bgr=deskewed,
        dehighlighted_gray=dehl_gray,
        enhanced_gray=enhanced_gray,
        clean_ocr_gray=clean_ocr_gray,
        binary_inv=binary_no_lines,
        clean_binary=clean_binary,
        scale_factor=scale_factor,
        skew_angle_deg=angle,
        laplacian_var=lap_var,
        contrast_range=contrast_range,
        low_quality=low_quality,
        flags=flags,
    )
