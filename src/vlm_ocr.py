"""Context-aware Vision-Language HTR engine (Qwen2-VL / Qwen2.5-VL 4-bit for 4GB VRAM).

Designed for NVIDIA GTX 1650 (4GB VRAM):
- Uses 4-bit NF4 quantization (compute dtype float16) via bitsandbytes
- Splits tall pages into overlapping horizontal reading bands so tiny handwriting
  is crisp and full-page bbox-grounding hallucinations never occur
- Uses deterministic decoding with repetition_penalty to stop greedy loops
- Deduplicates band overlaps and computes token probability confidence
"""

import os
from pathlib import Path
import re
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz
import torch

DEFAULT_VLM_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

REGION_TRANSCRIPTION_PROMPT = (
    "Read all handwritten words in this cropped notebook section from top to bottom "
    "(left column before right column if two columns exist). "
    "Check the far-left margin (to the left of any vertical margin line) and include "
    "question numbers (like Q.1, Q.3, Q1) and item numbers ((1), (2), 4)) at the start of their lines. "
    "Preserve exact wording and abbreviations (s/w, h/w, b/w, SE, BHE, RQ/GT, HLDA, DMA). "
    "Ignore scratched-out/crossed-out words and red teacher marks. "
    "Output ONLY the handwritten lines with no introductory sentence."
)

DIAGRAM_TRANSCRIPTION_PROMPT = (
    "Describe this hand-drawn diagram or graph in 3-4 concise factual lines: "
    "1) Heading/title if visible, 2) X-axis and Y-axis (or nodes/blocks), "
    "3) Visible written labels/phases, 4) Shape of the curve or arrow connections. "
    "Be strictly faithful to what is drawn."
)

INTRO_PREFIX_RE = re.compile(
    r"^(?:here (?:is|are) .*?:|the handwritten (?:text|notes) .*?:|transcription:)\s*",
    re.IGNORECASE,
)


def _clean_vlm_lines(raw_text: str) -> list[str]:
    """Strip markdown fences or conversational preambles from VLM output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    cleaned = INTRO_PREFIX_RE.sub("", cleaned).strip()

    lines: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        # Ignore stray bounding-box coordinate tokens if any ever appear.
        if re.fullmatch(r"\(\d+,\s*\d+\)\s*,\s*\(\d+,\s*\d+\)", s):
            continue
        lines.append(s)
    return lines


def _merge_overlapping_lines(band_lines_list: list[list[str]]) -> list[str]:
    """Merge lines across overlapping horizontal bands while removing duplicates and truncated prefixes."""
    merged: list[str] = []
    for band_lines in band_lines_list:
        for line in band_lines:
            norm = line.lower().strip()
            if not norm:
                continue
            replaced_existing = False
            is_dup = False
            start_idx = max(0, len(merged) - 8)
            for idx in range(start_idx, len(merged)):
                prev = merged[idx]
                p_norm = prev.lower().strip()
                if fuzz.ratio(norm, p_norm) >= 85:
                    if len(line) > len(prev):
                        merged[idx] = line
                    replaced_existing = True
                    break
                # Catch truncated band-edge prefix/suffix overlaps (e.g. first few words of a longer line).
                shorter, longer = (norm, p_norm) if len(norm) <= len(p_norm) else (p_norm, norm)
                if len(shorter) >= 12 and fuzz.partial_ratio(shorter, longer) >= 92:
                    if len(line) > len(prev):
                        merged[idx] = line
                    is_dup = True
                    break
            if not is_dup and not replaced_existing:
                merged.append(line)
    return merged


def _find_band_splits(
    binary_inv: Optional[np.ndarray],
    height: int,
    num_bands: int,
) -> list[int]:
    """Choose horizontal split y-coordinates on low-ink gaps between handwritten lines."""
    targets = [int(round(i * height / float(num_bands))) for i in range(1, num_bands)]
    if binary_inv is None or binary_inv.shape[0] != height:
        return targets

    row_ink = np.sum(binary_inv > 0, axis=1).astype(np.float32)
    row_smooth = np.convolve(row_ink, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    radius = max(12, int(0.06 * height))
    splits: list[int] = []
    for t in targets:
        lo = max(10, t - radius)
        hi = min(height - 10, t + radius)
        if hi <= lo:
            splits.append(t)
        else:
            best_rel = int(np.argmin(row_smooth[lo:hi]))
            splits.append(lo + best_rel)
    return splits


class ContextAwareVLMOCR:
    """4-bit quantized Qwen2-VL / Qwen2.5-VL handwritten page-to-NLP-text recognizer."""

    def __init__(
        self,
        model_name: str = DEFAULT_VLM_MODEL,
        model_cache_dir: Optional[str | Path] = None,
        use_4bit: bool = True,
        min_pixels: int = 128 * 28 * 28,
        max_pixels: Optional[int] = None,
    ) -> None:
        from transformers import AutoProcessor, BitsAndBytesConfig

        try:
            from transformers import AutoModelForImageTextToText as VLMModelClass
        except ImportError:
            from transformers import Qwen2VLForConditionalGeneration as VLMModelClass

        self.model_name = model_name
        self.has_cuda = torch.cuda.is_available()
        self.device = "cuda" if self.has_cuda else "cpu"

        free_mib = 0
        if self.has_cuda:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mib = int((free_bytes / (1024 * 1024)) * 0.92)
        if max_pixels is None:
            max_pixels = (1024 * 28 * 28) if free_mib >= 7000 else (640 * 28 * 28)

        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        cache_root = (
            Path(model_cache_dir)
            if model_cache_dir
            else (Path(__file__).resolve().parent.parent / "models" / "huggingface")
        )
        cache_root.mkdir(parents=True, exist_ok=True)

        processor_kwargs = {"cache_dir": str(cache_root)}
        model_kwargs: dict[str, Any] = {
            "cache_dir": str(cache_root),
            "dtype": torch.float16 if self.has_cuda else torch.float32,
            "use_kernels": False,
        }
        if self.has_cuda and use_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
            gpu_cap = max(3200, free_mib)
            model_kwargs["max_memory"] = {0: f"{gpu_cap}MiB", "cpu": "12GiB"}
        elif self.has_cuda:
            model_kwargs["device_map"] = "auto"

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_name, local_files_only=True, **processor_kwargs
            )
            self.model = VLMModelClass.from_pretrained(
                model_name, local_files_only=True, **model_kwargs
            )
        except Exception:
            self.processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)
            self.model = VLMModelClass.from_pretrained(model_name, **model_kwargs)

        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.min_pixels = min_pixels
            self.processor.image_processor.max_pixels = max_pixels

        self.model.eval()

    @torch.inference_mode()
    def transcribe_image(
        self,
        image_bgr: np.ndarray,
        prompt: str = REGION_TRANSCRIPTION_PROMPT,
        max_new_tokens: int = 320,
    ) -> dict[str, Any]:
        """Transcribe a single cropped region or section deterministically."""
        from qwen_vl_utils import process_vision_info

        rgb = (
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            if image_bgr.ndim == 3
            else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
        )
        pil_img = Image.fromarray(rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        target_dev = next(self.model.parameters()).device
        inputs = inputs.to(target_dev)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=6,
            output_scores=True,
            return_dict_in_generate=True,
        )

        prompt_len = inputs.input_ids.shape[1]
        gen_ids = outputs.sequences[:, prompt_len:]
        text = self.processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        conf = 0.80
        if outputs.scores:
            probs = [
                float(torch.softmax(step[0].float(), dim=-1).max().item())
                for step in outputs.scores
            ]
            conf = float(np.mean(probs)) if probs else 0.80

        return {
            "text": text,
            "mean_confidence": round(conf, 4),
            "token_count": int(gen_ids.shape[1]),
        }

    def transcribe_page_tiled(
        self,
        image_bgr: np.ndarray,
        num_bands: int = 4,
        overlap_frac: float = 0.05,
        prompt: str = REGION_TRANSCRIPTION_PROMPT,
        binary_inv: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Transcribe a full handwritten page via gap-aligned horizontal section bands."""
        h, w = image_bgr.shape[:2]
        if h < 260 or num_bands <= 1:
            single = self.transcribe_image(image_bgr, prompt=prompt, max_new_tokens=450)
            lines = _clean_vlm_lines(single["text"])
            return {
                "text": "\n".join(lines),
                "lines": lines,
                "mean_confidence": single["mean_confidence"],
                "bands": [single],
            }

        splits = _find_band_splits(binary_inv, h, num_bands)
        boundaries = [0] + splits + [h]
        pad = int(round(h * overlap_frac))
        band_outputs: list[dict[str, Any]] = []
        band_lines_list: list[list[str]] = []

        for idx in range(len(boundaries) - 1):
            y1 = max(0, boundaries[idx] - (pad if idx > 0 else 0))
            y2 = min(h, boundaries[idx + 1] + (pad if idx < len(boundaries) - 2 else 0))
            crop = image_bgr[y1:y2, 0:w]
            res = self.transcribe_image(crop, prompt=prompt, max_new_tokens=280)
            lines = _clean_vlm_lines(res["text"])
            band_outputs.append(
                {
                    "band_idx": idx,
                    "y_range": [y1, y2],
                    "mean_confidence": res["mean_confidence"],
                    "lines": lines,
                }
            )
            band_lines_list.append(lines)

        merged_lines = _merge_overlapping_lines(band_lines_list)
        confs = [b["mean_confidence"] for b in band_outputs if b["lines"]]
        mean_conf = float(np.mean(confs)) if confs else 0.0

        return {
            "text": "\n".join(merged_lines),
            "lines": merged_lines,
            "mean_confidence": round(mean_conf, 4),
            "bands": band_outputs,
        }

    def transcribe_diagram(self, diagram_bgr: np.ndarray) -> dict[str, Any]:
        """Convert a cropped hand-drawn diagram/graph into structured NLP text."""
        res = self.transcribe_image(
            diagram_bgr,
            prompt=DIAGRAM_TRANSCRIPTION_PROMPT,
            max_new_tokens=160,
        )
        lines = _clean_vlm_lines(res["text"])
        return {
            "nlp_description": "\n".join(lines),
            "mean_confidence": res["mean_confidence"],
        }

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 512,
    ) -> str:
        """Run deterministic text-only generation on the loaded Qwen2-VL model."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_text],
            padding=True,
            return_tensors="pt",
        )
        target_dev = next(self.model.parameters()).device
        inputs = inputs.to(target_dev)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
        )
        prompt_len = inputs.input_ids.shape[1]
        gen_ids = outputs[:, prompt_len:]
        return self.processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
