"""End-to-end Handwritten Answer Sheet -> Clean NLP Text pipeline.

Supports two backends:
- `vlm` (default): Context-aware 4-bit Qwen2-VL / Qwen2.5-VL for full-page handwritten accuracy
- `trocr`: Line-level CRAFT detector + TrOCR (FP16) + EasyOCR ensemble (supports LoRA adapters)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Literal, Optional

import cv2

from src.detect_lines import detect_diagram_regions, detect_text_lines_craft
from src.nlp_postprocess import assemble_nlp_text, normalize_line_text
from src.preprocess import preprocess_page
from src.recognize_htr import HandwritingRecognizer
from src.vlm_ocr import ContextAwareVLMOCR, DEFAULT_VLM_MODEL

BackendType = Literal["vlm", "trocr"]


def _structure_vlm_text(raw_text: str, confidence: float) -> dict[str, Any]:
    """Convert raw multi-line VLM transcript into clean NLP paragraphs and line dicts."""
    paragraphs = [
        normalize_line_text(line)
        for line in raw_text.splitlines()
        if normalize_line_text(line)
    ]
    lines = [
        {
            "line_id": idx,
            "text": para,
            "combined_conf": round(confidence, 4),
            "needs_review": confidence < 0.72,
        }
        for idx, para in enumerate(paragraphs)
    ]
    return {
        "clean_text": "\n".join(paragraphs),
        "paragraphs": paragraphs,
        "lines": lines,
        "uncertain_spans": [ln for ln in lines if ln["needs_review"]],
        "mean_confidence": round(confidence, 4),
    }


def extract_nlp_text(
    image_path: str | Path,
    output_dir: str | Path = "outputs",
    backend: BackendType = "vlm",
    vlm_model: str = DEFAULT_VLM_MODEL,
    lora_adapter_dir: Optional[str] = None,
    recognizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Run preprocessing -> HTR (`vlm` or `trocr`) -> clean NLP text + JSON."""
    img_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_tag = img_path.stem

    pre = preprocess_page(img_path)
    cv2.imwrite(str(out_dir / f"{page_tag}_clean_binary.jpg"), pre.clean_binary)
    cv2.imwrite(str(out_dir / f"{page_tag}_clean_ocr_gray.jpg"), pre.clean_ocr_gray)

    diagrams_info: list[dict[str, Any]] = []
    if backend == "vlm":
        vlm = recognizer or ContextAwareVLMOCR(model_name=vlm_model)
        diag_bboxes, diag_paths = detect_diagram_regions(
            binary_inv=pre.binary_inv,
            deskewed_bgr=pre.deskewed_bgr,
            output_dir=out_dir / f"{page_tag}_artifacts" / "diagrams",
            page_tag=page_tag,
        )
        # Trim only the pure-white 15% rotation border so left-margin question numbers
        # (Q.1, Q.3) and bottom lines are never clipped.
        dh, dw = pre.deskewed_bgr.shape[:2]
        gray_deskew = cv2.cvtColor(pre.deskewed_bgr, cv2.COLOR_BGR2GRAY)
        non_white = gray_deskew < 248
        ys = non_white.any(axis=1).nonzero()[0]
        xs = non_white.any(axis=0).nonzero()[0]
        if ys.size > 0 and xs.size > 0:
            y1 = max(0, int(ys[0]) - 6)
            y2 = min(dh, int(ys[-1]) + 6)
            x1 = max(0, int(xs[0]) - 6)
            x2 = min(dw, int(xs[-1]) + 6)
        else:
            y1, y2, x1, x2 = 0, dh, 0, dw
        vlm_input = pre.deskewed_bgr[y1:y2, x1:x2]
        vlm_bin = pre.binary_inv[y1:y2, x1:x2]
        vlm_res = vlm.transcribe_page_tiled(vlm_input, num_bands=4, overlap_frac=0.07, binary_inv=vlm_bin)
        nlp_dict = _structure_vlm_text(vlm_res["text"], vlm_res["mean_confidence"])

        # Extract structured NLP descriptions for every detected diagram crop.
        vis = pre.deskewed_bgr.copy()
        for did, (bbox, dpath) in enumerate(zip(diag_bboxes, diag_paths)):
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            diag_crop = pre.deskewed_bgr[y1:y2, x1:x2]
            diag_res = vlm.transcribe_diagram(diag_crop)
            diagrams_info.append(
                {
                    "diagram_id": did,
                    "bbox": bbox,
                    "crop_path": dpath,
                    "nlp_description": diag_res["nlp_description"],
                    "confidence": diag_res["mean_confidence"],
                }
            )
        cv2.imwrite(str(out_dir / f"{page_tag}_debug.jpg"), vis)

        if diagrams_info:
            diag_blocks = [
                f"[DIAGRAM {d['diagram_id']}]\n{d['nlp_description']}"
                for d in diagrams_info
                if d["nlp_description"]
            ]
            if diag_blocks:
                nlp_dict["clean_text"] = (
                    nlp_dict["clean_text"] + "\n\n" + "\n\n".join(diag_blocks)
                ).strip()
        device_name = vlm.device
    else:
        htr = recognizer or HandwritingRecognizer(lora_adapter_dir=lora_adapter_dir)
        layout = detect_text_lines_craft(
            deskewed_bgr=pre.deskewed_bgr,
            clean_ocr_gray=pre.clean_ocr_gray,
            binary_inv=pre.binary_inv,
            output_dir=out_dir / f"{page_tag}_artifacts",
            reader=htr.reader,
            page_tag=page_tag,
        )
        diag_bboxes = layout.diagram_bboxes
        diag_paths = layout.diagram_paths

        vis = pre.deskewed_bgr.copy()
        for dx1, dy1, dx2, dy2 in diag_bboxes:
            cv2.rectangle(vis, (dx1, dy1), (dx2, dy2), (0, 0, 255), 2)
        for ln in layout.lines:
            x1, y1, x2, y2 = ln.bbox
            color = (0, 165, 255) if ln.strike else (0, 180, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.imwrite(str(out_dir / f"{page_tag}_debug.jpg"), vis)

        recognized = [
            htr.recognize_line(
                line_id=ln.line_id,
                bbox=ln.bbox,
                crop_path=ln.crop_path,
                column_idx=ln.column_idx,
                strike=ln.strike,
            ).to_dict()
            for ln in layout.lines
        ]
        nlp_dict = assemble_nlp_text(recognized).to_dict()
        device_name = htr.device

    result = {
        "source_image": str(img_path),
        "backend": backend,
        "model": vlm_model if backend == "vlm" else "microsoft/trocr-base-handwritten",
        "device": device_name,
        "preprocessing": {
            "scale_factor": round(pre.scale_factor, 3),
            "skew_angle_deg": round(pre.skew_angle_deg, 3),
            "laplacian_var": round(pre.laplacian_var, 2),
            "contrast_range": round(pre.contrast_range, 2),
            "low_quality": pre.low_quality,
            "flags": pre.flags,
        },
        "diagrams": diagrams_info if diagrams_info else [
            {"diagram_id": i, "bbox": b, "crop_path": p}
            for i, (b, p) in enumerate(zip(diag_bboxes, diag_paths))
        ],
        "diagrams_excluded": {
            "count": len(diag_bboxes),
            "bboxes": diag_bboxes,
            "crop_paths": diag_paths,
        },
        **nlp_dict,
    }

    (out_dir / f"{page_tag}_nlp.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{page_tag}_clean.txt").write_text(result["clean_text"], encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert handwritten sheet image to clean NLP text.")
    parser.add_argument("image_path", help="Path to handwritten answer sheet image")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output JSON, crops, and text")
    parser.add_argument("--backend", choices=["vlm", "trocr"], default="vlm", help="HTR backend")
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="HuggingFace VLM model id")
    parser.add_argument("--lora-dir", default=None, help="Optional fine-tuned TrOCR LoRA adapter directory")
    args = parser.parse_args()

    res = extract_nlp_text(
        image_path=args.image_path,
        output_dir=args.output_dir,
        backend=args.backend,
        vlm_model=args.vlm_model,
        lora_adapter_dir=args.lora_dir,
    )
    print(
        f"Backend: {res['backend']} ({res['device']}) | Lines: {len(res['lines'])} | "
        f"Mean conf: {res['mean_confidence']:.3f}"
    )
    print("--- CLEAN NLP TEXT ---")
    print(res["clean_text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
