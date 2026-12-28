"""CRAFT text-line detection, diagram/spiral exclusion, and reading-order clustering."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class DetectedLine:
    """Single padded text-line crop ready for HTR."""

    line_id: int
    bbox: list[int]  # [x1, y1, x2, y2]
    crop_path: str
    column_idx: int = 0
    strike: bool = False


@dataclass
class LayoutResult:
    """Detected text lines and excluded diagram regions for one page."""

    lines: list[DetectedLine]
    diagram_bboxes: list[list[int]] = field(default_factory=list)
    diagram_paths: list[str] = field(default_factory=list)


def detect_strikethrough(crop_binary_inv: np.ndarray) -> bool:
    """Return True if a strong horizontal strikeout crosses >= 55% of the line middle.

    Must be called on ruled-line-removed `binary_inv` so notebook lines are never
    misclassified as strikethroughs.
    """
    if crop_binary_inv.size == 0:
        return False
    h, w = crop_binary_inv.shape[:2]
    if h < 12 or w < 30:
        return False
    mid = crop_binary_inv[int(0.35 * h) : int(0.65 * h), :]
    if mid.size == 0:
        return False
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(0.55 * w)), 1))
    detected = cv2.morphologyEx(mid, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    return float(np.max(np.mean(detected > 0, axis=1))) >= 0.55


def detect_diagram_regions(
    binary_inv: np.ndarray,
    deskewed_bgr: np.ndarray,
    output_dir: Path,
    page_tag: str = "page",
) -> tuple[list[list[int]], list[str]]:
    """Detect non-text diagram/plot regions and save crops separately."""
    """Detect non-text diagram/plot/flowchart regions and save crops separately."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = binary_inv.shape[:2]
    page_area = float(h * w)

    work = binary_inv.copy()
    bx_left = max(4, int(0.06 * w))
    bx_left = max(4, int(0.08 * w))
    bx_right = max(4, int(0.12 * w))
    by = max(4, int(0.05 * h))
    work[:by, :] = 0
    work[h - by :, :] = 0
    work[:, :bx_left] = 0
    work[:, w - bx_right :] = 0

    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, int(0.35 * h))))
    long_verticals = cv2.morphologyEx(work, cv2.MORPH_OPEN, vert_kernel, iterations=1)
    work = cv2.subtract(work, long_verticals)
    # Strategy 1: Axis-anchored plot/graph detection (handles plots whose x-axis sits on a ruled line).
    vlen = max(35, int(0.07 * h))
    vmask = cv2.morphologyEx(work, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, vlen)))
    v_cnts, _ = cv2.findContours(
        cv2.dilate(vmask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidate_boxes: list[list[int]] = []
    axes_info: list[tuple[int, int, int, int]] = []
    for cnt in v_cnts:
        ax, ay, aw, ah = cv2.boundingRect(cnt)
        if ah < vlen or ah > int(0.45 * h) or aw > int(0.06 * w):
            continue
        axes_info.append((ax, ay, aw, ah))

    axes_info.sort(key=lambda a: a[0])
    for idx_a, (ax, ay, aw, ah) in enumerate(axes_info):
        # Expand left slightly for y-axis label, and right until next same-row axis or edge.
        same_row_right = [
            ox
            for idx_b, (ox, oy, _, oh) in enumerate(axes_info)
            if idx_b > idx_a and oy < (ay + ah) and (oy + oh) > ay
        ]
        next_axis_x = min(same_row_right) if same_row_right else (w - bx_right)
        x1 = max(bx_left, ax - int(0.10 * w))
        x2 = min(w - bx_right, next_axis_x - int(0.02 * w), ax + int(0.38 * w))
        y1 = max(by, ay - int(0.075 * h))
        y2 = min(h - by, ay + ah + int(0.05 * h))
        if (x2 - x1) >= int(0.14 * w) and (y2 - y1) >= int(0.08 * h):
            roi = work[y1:y2, x1:x2]
            ink_density = float(np.mean(roi > 0))
            if 0.008 <= ink_density <= 0.22:
                candidate_boxes.append([x1, y1, x2, y2])

    # Strategy 2: Scale-aware morphological closing for boxed diagrams / flowcharts.
    kx = max(11, w // 45)
    ky = max(9, h // 65)
    closed = cv2.morphologyEx(
        work,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)),
        iterations=1,
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        box_area = float(bw * bh)
        if box_area < 0.015 * page_area or box_area > 0.40 * page_area:
            continue
        if bh < int(0.08 * h) or bw < int(0.14 * w):
            continue
        if max(bw / float(bh), bh / float(bw)) > 5.0:
            continue

        roi = work[y : y + bh, x : x + bw]
        ink_density = float(np.mean(roi > 0))
        if ink_density > 0.22:
            continue

        v_len_box = max(24, int(0.40 * bh))
        h_len_box = max(35, int(0.30 * bw))
        has_vert = bool(
            np.any(cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len_box))) > 0)
        )
        has_horiz = bool(
            np.any(cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len_box, 1))) > 0)
        )
        if has_vert and (has_horiz or ink_density <= 0.16):
            cand = [int(x), int(y), int(x + bw), int(y + bh)]
            if not _boxes_overlap_diagram(cand, candidate_boxes, iou_thresh=0.30):
                candidate_boxes.append(cand)

    candidate_boxes.sort(key=lambda b: (b[1], b[0]))
    bboxes: list[list[int]] = []
    paths: list[str] = []
    for idx, (x1, y1, x2, y2) in enumerate(candidate_boxes):
        crop_path = output_dir / f"{page_tag}_diagram_{idx}.jpg"
        cv2.imwrite(str(crop_path), deskewed_bgr[y1:y2, x1:x2])
        bboxes.append([int(x1), int(y1), int(x2), int(y2)])
        paths.append(str(crop_path))

    return bboxes, paths


def _boxes_overlap_diagram(box: list[int], diagram_bboxes: list[list[int]], iou_thresh: float = 0.35) -> bool:
    """Return True if a detected text box falls mostly inside a diagram box."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    for dx1, dy1, dx2, dy2 in diagram_bboxes:
        ix1, iy1 = max(x1, dx1), max(y1, dy1)
        ix2, iy2 = min(x2, dx2), min(y2, dy2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            if inter / float(area) >= iou_thresh:
                return True
    return False


def _split_box_columns(box: list[int], binary_inv: np.ndarray, med_h: float) -> list[list[int]]:
    """Split a wide multi-column box vertically if a blank gutter exists."""
    x1, y1, x2, y2 = box
    bw = x2 - x1
    if bw < max(120.0, 5.0 * med_h):
        return [box]
    roi = binary_inv[y1:y2, x1:x2] > 0
    if roi.size == 0:
        return [box]
    col_ink = np.sum(roi, axis=0)
    gutter_min = max(18, int(1.6 * med_h))
    low = col_ink <= max(1, int(0.015 * (y2 - y1)))

    splits: list[int] = []
    run_start: Optional[int] = None
    for x in range(int(0.15 * bw), int(0.85 * bw)):
        if low[x]:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None and (x - run_start) >= gutter_min:
                splits.append(x1 + (run_start + x) // 2)
            run_start = None

    if not splits:
        return [box]

    cols: list[list[int]] = []
    prev_x = x1
    for sx in splits + [x2]:
        if (sx - prev_x) >= 16:
            cols.append([prev_x, y1, sx, y2])
        prev_x = sx
    return cols or [box]


def _split_tall_box(
    box: list[int],
    binary_inv: np.ndarray,
    med_h: float,
) -> list[list[int]]:
    """Split merged multi-line boxes by column gutters and horizontal valleys."""
    col_boxes = _split_box_columns(box, binary_inv, med_h)
    out: list[list[int]] = []
    for cbox in col_boxes:
        x1, y1, x2, y2 = cbox
        bh = y2 - y1
        if bh <= max(36.0, 1.8 * med_h):
            out.append(cbox)
            continue

        roi = binary_inv[y1:y2, x1:x2] > 0
        if roi.size == 0:
            out.append(cbox)
            continue
        row_ink = np.sum(roi, axis=1).astype(np.float32)
        # Smooth slightly to ignore single-pixel gaps inside characters.
        row_smooth = np.convolve(row_ink, np.ones(3, dtype=np.float32) / 3.0, mode="same")
        peak = float(np.max(row_smooth))
        thresh = max(1.5, 0.14 * peak)
        active = row_smooth >= thresh

        sub_boxes: list[list[int]] = []
        in_line = False
        start = 0
        for y in range(bh):
            if active[y]:
                if not in_line:
                    in_line = True
                    start = y
            elif in_line:
                if (y - start) >= 10:
                    # Trim tight x-bounds for this sub-line.
                    xs = np.where(np.sum(roi[start:y, :], axis=0) > 0)[0]
                    if xs.size > 0:
                        sub_boxes.append([x1 + int(xs[0]), y1 + start, x1 + int(xs[-1]) + 1, y1 + y])
                in_line = False
        if in_line and (bh - start) >= 10:
            xs = np.where(np.sum(roi[start:bh, :], axis=0) > 0)[0]
            if xs.size > 0:
                sub_boxes.append([x1 + int(xs[0]), y1 + start, x1 + int(xs[-1]) + 1, y2])

        out.extend(sub_boxes if len(sub_boxes) > 1 else [cbox])
    return out


def group_boxes_reading_order(
    raw_boxes: list[list[int]],
    page_width: int,
    page_height: int,
    binary_inv: Optional[np.ndarray] = None,
) -> list[tuple[list[int], int]]:
    """Sort word/phrase boxes into reading-order lines without merging separate columns."""
    if not raw_boxes:
        return []

    heights = sorted(b[3] - b[1] for b in raw_boxes)
    med_h = float(np.median(heights[: max(1, (len(heights) * 3) // 4)])) if heights else 24.0
    col_split_gap = max(28.0, 1.9 * med_h)

    split_boxes: list[list[int]] = []
    for box in raw_boxes:
        if binary_inv is not None:
            split_boxes.extend(_split_tall_box(box, binary_inv, med_h))
        else:
            split_boxes.append(box)

    sorted_y = sorted(split_boxes, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    rows: list[list[list[int]]] = []
    for box in sorted_y:
        yc = (box[1] + box[3]) / 2.0
        bh = box[3] - box[1]
        placed = False
        for row in rows:
            row_yc = float(np.mean([(r[1] + r[3]) / 2.0 for r in row]))
            row_h = float(np.mean([r[3] - r[1] for r in row]))
            if abs(yc - row_yc) <= 0.45 * min(row_h, bh):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered_lines: list[tuple[list[int], int]] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        chunks: list[list[list[int]]] = [[row[0]]]
        for box in row[1:]:
            prev = chunks[-1][-1]
            gap = box[0] - prev[2]
            if gap > col_split_gap:
                chunks.append([box])
            else:
                chunks[-1].append(box)

        for col_idx, chunk in enumerate(chunks):
            x1 = min(b[0] for b in chunk)
            y1 = min(b[1] for b in chunk)
            x2 = max(b[2] for b in chunk)
            y2 = max(b[3] for b in chunk)
            ordered_lines.append(([x1, y1, x2, y2], col_idx))

    return ordered_lines


def detect_text_lines_craft(
    deskewed_bgr: np.ndarray,
    clean_ocr_gray: np.ndarray,
    binary_inv: np.ndarray,
    output_dir: Path,
    reader: Any,
    page_tag: str = "page",
    pad_ratio_y: float = 0.10,
    pad_x: int = 8,
) -> LayoutResult:
    """Detect handwritten word/line boxes with CRAFT, exclude diagrams, and save clean crops."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = deskewed_bgr.shape[:2]

    diag_bboxes, diag_paths = detect_diagram_regions(
        binary_inv=binary_inv,
        deskewed_bgr=deskewed_bgr,
        output_dir=output_dir / "diagrams",
        page_tag=page_tag,
    )

    # Run CRAFT on de-highlighted, ruled-line-cleaned image so notebook lines don't bridge rows.
    clean_bgr = cv2.cvtColor(clean_ocr_gray, cv2.COLOR_GRAY2BGR)
    craft_input = clean_bgr.copy()
    right_border = max(4, int(0.11 * w))
    left_border = max(4, int(0.05 * w))
    top_bottom = max(4, int(0.04 * h))
    craft_input[:, :left_border] = 255
    craft_input[:, w - right_border :] = 255
    craft_input[:top_bottom, :] = 255
    craft_input[h - top_bottom :, :] = 255

    horiz_list, free_list = reader.detect(
        craft_input,
        text_threshold=0.55,
        low_text=0.30,
        link_threshold=0.60,
        slope_ths=0.10,
        ycenter_ths=0.10,
        height_ths=0.10,
        width_ths=0.30,
        add_margin=0.02,
    )

    raw_boxes: list[list[int]] = []
    for box in horiz_list[0] if horiz_list else []:
        x1, x2, y1, y2 = [int(v) for v in box]
        if (x2 - x1) < 10 or (y2 - y1) < 8:
            continue
        xyxy = [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
        if not _boxes_overlap_diagram(xyxy, diag_bboxes):
            raw_boxes.append(xyxy)

    for poly in free_list[0] if free_list else []:
        xs = [int(pt[0]) for pt in poly]
        ys = [int(pt[1]) for pt in poly]
        xyxy = [max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))]
        if (xyxy[2] - xyxy[0]) < 10 or (xyxy[3] - xyxy[1]) < 8:
            continue
        if not _boxes_overlap_diagram(xyxy, diag_bboxes):
            raw_boxes.append(xyxy)

    grouped = group_boxes_reading_order(raw_boxes, page_width=w, page_height=h, binary_inv=binary_inv)

    lines_dir = output_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    detected_lines: list[DetectedLine] = []
    for idx, (bbox, col_idx) in enumerate(grouped):
        x1, y1, x2, y2 = bbox
        lh = max(1, y2 - y1)
        py = max(2, int(round(lh * pad_ratio_y)))
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - py)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + py)

        strike = detect_strikethrough(binary_inv[py1:py2, px1:px2])
        crop_clean = clean_bgr[py1:py2, px1:px2]
        crop_path = lines_dir / f"{page_tag}_line_{idx:03d}.jpg"
        cv2.imwrite(str(crop_path), crop_clean)
        detected_lines.append(
            DetectedLine(
                line_id=idx,
                bbox=[px1, py1, px2, py2],
                crop_path=str(crop_path),
                column_idx=col_idx,
                strike=strike,
            )
        )

    return LayoutResult(
        lines=detected_lines,
        diagram_bboxes=diag_bboxes,
        diagram_paths=diag_paths,
    )
