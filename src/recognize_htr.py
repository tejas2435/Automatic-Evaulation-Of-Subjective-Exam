"""Handwritten Text Recognition (HTR) engine using TrOCR (CUDA FP16) + EasyOCR ensemble.

Features:
- Loads microsoft/trocr-base-handwritten (plus optional PEFT LoRA adapter)
- Runs in FP16 on NVIDIA CUDA GPU when available (GTX 1650 compatible <1.5GB VRAM)
- Resizes line crops to height ~100px, width <= 600px preserving aspect ratio
- Computes calibrated sequence token probability confidence from TrOCR generation scores
- Cross-checks with EasyOCR recognizer using rapidfuzz similarity
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz
import torch


@dataclass
class RecognizedLine:
    """Structured HTR result for a single detected line crop."""

    line_id: int
    bbox: list[int]
    column_idx: int
    strike: bool
    text: str
    trocr_text: str
    easyocr_text: str
    trocr_conf: float
    easyocr_conf: float
    combined_conf: float
    agreement: float
    needs_review: bool
    crop_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id,
            "bbox": self.bbox,
            "column_idx": self.column_idx,
            "strike": self.strike,
            "text": self.text,
            "trocr_text": self.trocr_text,
            "easyocr_text": self.easyocr_text,
            "trocr_conf": round(self.trocr_conf, 4),
            "easyocr_conf": round(self.easyocr_conf, 4),
            "combined_conf": round(self.combined_conf, 4),
            "agreement": round(self.agreement, 4),
            "needs_review": self.needs_review,
            "crop_path": self.crop_path,
        }


def resize_for_trocr(
    line_img: np.ndarray,
    target_height: int = 100,
    max_width: int = 600,
) -> np.ndarray:
    """Resize line crop to height ~100px and width <= 600px preserving aspect ratio."""
    h, w = line_img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty crop passed to resize_for_trocr")

    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    new_h = target_height
    if new_w > max_width:
        cap_scale = max_width / float(w)
        new_w = max_width
        new_h = max(1, int(round(h * cap_scale)))

    interp = cv2.INTER_AREA if new_h < h else cv2.INTER_CUBIC
    return cv2.resize(line_img, (new_w, new_h), interpolation=interp)


class HandwritingRecognizer:
    """Hybrid CRAFT/EasyOCR + TrOCR handwritten line recognizer."""

    def __init__(
        self,
        trocr_model_name: str = "microsoft/trocr-base-handwritten",
        lora_adapter_dir: Optional[str] = None,
        use_gpu: Optional[bool] = None,
        model_cache_dir: Optional[str | Path] = None,
    ) -> None:
        import easyocr
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        if use_gpu is None:
            use_gpu = torch.cuda.is_available()
        self.device = "cuda" if use_gpu else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        cache_root = Path(model_cache_dir) if model_cache_dir else (Path(__file__).resolve().parent.parent / "models")
        easyocr_dir = cache_root / "easyocr"
        hf_dir = cache_root / "huggingface"
        easyocr_dir.mkdir(parents=True, exist_ok=True)
        hf_dir.mkdir(parents=True, exist_ok=True)

        self.reader = easyocr.Reader(
            ["en"],
            gpu=(self.device == "cuda"),
            model_storage_directory=str(easyocr_dir),
            user_network_directory=str(easyocr_dir),
            download_enabled=not (easyocr_dir / "craft_mlt_25k.pth").exists(),
            verbose=False,
        )
        try:
            self.processor = TrOCRProcessor.from_pretrained(
                trocr_model_name, cache_dir=str(hf_dir), local_files_only=True
            )
            model = VisionEncoderDecoderModel.from_pretrained(
                trocr_model_name, cache_dir=str(hf_dir), local_files_only=True
            )
        except Exception:
            self.processor = TrOCRProcessor.from_pretrained(trocr_model_name, cache_dir=str(hf_dir))
            model = VisionEncoderDecoderModel.from_pretrained(trocr_model_name, cache_dir=str(hf_dir))

        if lora_adapter_dir and Path(lora_adapter_dir).exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, lora_adapter_dir)

        self.model = model.to(self.device, dtype=self.dtype)
        self.model.eval()

    @torch.inference_mode()
    def recognize_trocr(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Run TrOCR on a single line crop and compute calibrated token confidence."""
        resized = resize_for_trocr(crop_bgr, target_height=100, max_width=600)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(self.device, dtype=self.dtype)

        outputs = self.model.generate(
            pixel_values,
            max_new_tokens=64,
            num_beams=3,
            no_repeat_ngram_size=3,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True,
        )
        text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()

        # Sequence confidence from beam/transition score or softmax token probs.
        conf = 0.75
        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            raw_score = float(outputs.sequences_scores[0].item())
            conf = float(np.clip(np.exp(raw_score), 0.0, 1.0))
        elif outputs.scores:
            probs = [float(torch.softmax(step[0].float(), dim=-1).max().item()) for step in outputs.scores]
            conf = float(np.mean(probs)) if probs else 0.75
        return text, conf

    def recognize_easyocr(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Run EasyOCR recognizer on the same line crop as an ensemble cross-check."""
        h, w = crop_bgr.shape[:2]
        if h < 8 or w < 8:
            return "", 0.0
        results = self.reader.recognize(
            crop_bgr,
            horizontal_list=[[0, w, 0, h]],
            free_list=[],
            detail=1,
        )
        if not results:
            return "", 0.0
        texts = [str(r[1]).strip() for r in results if len(r) >= 3 and str(r[1]).strip()]
        confs = [float(r[2]) for r in results if len(r) >= 3 and str(r[1]).strip()]
        if not texts:
            return "", 0.0
        return " ".join(texts), float(np.mean(confs))

    def recognize_line(
        self,
        line_id: int,
        bbox: list[int],
        crop_path: str,
        column_idx: int = 0,
        strike: bool = False,
        review_threshold: float = 0.72,
    ) -> RecognizedLine:
        """Recognize one crop with TrOCR + EasyOCR and fuse confidence."""
        crop_bgr = cv2.imread(crop_path)
        if crop_bgr is None:
            raise FileNotFoundError(f"Could not read crop: {crop_path}")

        trocr_text, trocr_conf = self.recognize_trocr(crop_bgr)
        easy_text, easy_conf = self.recognize_easyocr(crop_bgr)

        agreement = (
            fuzz.ratio(trocr_text.lower(), easy_text.lower()) / 100.0
            if (trocr_text and easy_text)
            else 0.0
        )

        # Fuse TrOCR + EasyOCR: TrOCR leads on cursive handwriting,
        # while EasyOCR boosts confidence on agreement or rescues empty TrOCR outputs.
        if not trocr_text and easy_text:
            chosen = easy_text
            combined_conf = 0.75 * easy_conf
        elif not easy_text:
            chosen = trocr_text
            combined_conf = 0.85 * trocr_conf
        elif agreement >= 0.80:
            chosen = trocr_text
            combined_conf = min(1.0, 0.65 * trocr_conf + 0.35 * easy_conf + 0.08)
        elif easy_conf > trocr_conf + 0.25 and len(easy_text) >= 3:
            chosen = easy_text
            combined_conf = 0.5 * trocr_conf + 0.5 * easy_conf
        else:
            chosen = trocr_text
            combined_conf = 0.65 * trocr_conf + 0.35 * easy_conf

        needs_review = (combined_conf < review_threshold) or (agreement < 0.45 and bool(easy_text))

        return RecognizedLine(
            line_id=line_id,
            bbox=bbox,
            column_idx=column_idx,
            strike=strike,
            text=chosen,
            trocr_text=trocr_text,
            easyocr_text=easy_text,
            trocr_conf=trocr_conf,
            easyocr_conf=easy_conf,
            combined_conf=float(np.clip(combined_conf, 0.0, 1.0)),
            agreement=agreement,
            needs_review=needs_review,
            crop_path=crop_path,
        )
