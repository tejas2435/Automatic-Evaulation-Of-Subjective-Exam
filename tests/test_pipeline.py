"""Unit tests for preprocessing, reading-order clustering, TrOCR resize, and NLP postprocessing."""

from pathlib import Path
import shutil
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detect_lines import detect_diagram_regions, group_boxes_reading_order  # noqa: E402
from src.nlp_postprocess import assemble_nlp_text  # noqa: E402
from src.pipeline import _structure_vlm_text  # noqa: E402
from src.preprocess import preprocess_page  # noqa: E402
from src.recognize_htr import resize_for_trocr  # noqa: E402
from src.vlm_ocr import _find_band_splits  # noqa: E402


class TestHandwritingToNLP(unittest.TestCase):
    """Core pipeline tests independent of model weights."""

    def test_preprocess_sample_01(self) -> None:
        sample = ROOT / "data" / "raw_images" / "sample_01.jpg"
        self.assertTrue(sample.exists())
        pre = preprocess_page(sample)
        self.assertGreaterEqual(pre.deskewed_bgr.shape[1], 1000)
        self.assertFalse(pre.low_quality)

    def test_reading_order_splits_wide_column_gaps(self) -> None:
        boxes = [
            [50, 100, 180, 130],   # col 0
            [500, 102, 650, 132],  # col 1 (wide gutter > 2.2 * 30)
            [50, 150, 120, 180],   # row 2 word 1
            [135, 152, 220, 182],  # row 2 word 2 (small word gap -> merged)
        ]
        grouped = group_boxes_reading_order(boxes, page_width=800, page_height=1000)
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped[0][1], 0)
        self.assertEqual(grouped[1][1], 1)
        self.assertEqual(grouped[2][0], [50, 150, 220, 182])

    def test_resize_for_trocr_bounds(self) -> None:
        wide = np.zeros((20, 1400, 3), dtype=np.uint8)
        out = resize_for_trocr(wide)
        self.assertLessEqual(out.shape[1], 600)
        self.assertLessEqual(out.shape[0], 100)

    def test_nlp_postprocess_dehyphenates_and_filters_strike(self) -> None:
        lines = [
            {
                "line_id": 0,
                "bbox": [10, 10, 200, 40],
                "strike": False,
                "text": "Software engineer-",
                "combined_conf": 0.90,
                "needs_review": False,
                "crop_path": "a.jpg",
            },
            {
                "line_id": 1,
                "bbox": [10, 45, 200, 75],
                "strike": False,
                "text": "ing is systematic.",
                "combined_conf": 0.88,
                "needs_review": False,
                "crop_path": "b.jpg",
            },
            {
                "line_id": 2,
                "bbox": [10, 80, 150, 110],
                "strike": True,
                "text": "wrong line",
                "combined_conf": 0.50,
                "needs_review": True,
                "crop_path": "c.jpg",
            },
        ]
        nlp = assemble_nlp_text(lines)
        self.assertIn("Software engineering is systematic.", nlp.clean_text)
        self.assertNotIn("wrong line", nlp.clean_text)
        self.assertEqual(len(nlp.uncertain_spans), 0)

    def test_structure_vlm_text_preserves_lines_and_flags_low_conf(self) -> None:
        raw = "Operating Procedures -\n\n1. System Overview\n2. Beginner's Guide Tutorial"
        res = _structure_vlm_text(raw, confidence=0.88)
        self.assertEqual(len(res["paragraphs"]), 3)
        self.assertEqual(res["mean_confidence"], 0.88)
        self.assertEqual(len(res["uncertain_spans"]), 0)

        low = _structure_vlm_text("Unclear line", confidence=0.60)
        self.assertEqual(len(low["uncertain_spans"]), 1)

    def test_detect_diagram_regions_on_sample_01(self) -> None:
        sample = ROOT / "data" / "raw_images" / "sample_01.jpg"
        pre = preprocess_page(sample)
        out_dir = ROOT / "outputs" / "_test_diag_tmp"
        try:
            bboxes, paths = detect_diagram_regions(
                pre.binary_inv, pre.deskewed_bgr, out_dir, page_tag="test"
            )
            self.assertEqual(len(bboxes), 2)
            self.assertEqual(len(paths), 2)
            for p in paths:
                self.assertTrue(Path(p).exists())
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_find_band_splits_prefers_blank_gap(self) -> None:
        bin_inv = np.full((400, 200), 255, dtype=np.uint8)
        # Create a clear blank inter-line gap around y=195..210
        bin_inv[192:212, :] = 0
        splits = _find_band_splits(bin_inv, height=400, num_bands=2)
        self.assertEqual(len(splits), 1)
        self.assertTrue(192 <= splits[0] <= 212)

    def test_gradio_ui_builds(self) -> None:
        import gradio as gr
        from app import build_ui

        demo = build_ui(default_vlm="Qwen/Qwen2-VL-2B-Instruct")
        self.assertIsInstance(demo, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
