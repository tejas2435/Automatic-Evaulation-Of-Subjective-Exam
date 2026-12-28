"""Confidence-gated NLP post-processing for handwritten answer transcripts.

Transforms raw recognized line objects into clean, structured NLP-ready text:
- Drops struck-through lines
- Preserves question headings, numbered/bulleted lists, and column splits
- De-hyphenates wrapped words across line breaks
- Flags low-confidence spans for active-learning / human review without
  hallucinating or silently rewriting domain abbreviations
"""

from dataclasses import dataclass
import re
from typing import Any

LIST_PREFIX_RE = re.compile(r"^\s*(?:Q\.?\s*\d*|\d+[.)]|\(?[a-zA-Z]\)|[-*>])\s+")
MULTISPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass
class NLPOutput:
    """Clean NLP-ready text and structured document representation."""

    clean_text: str
    paragraphs: list[str]
    lines: list[dict[str, Any]]
    uncertain_spans: list[dict[str, Any]]
    mean_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_text": self.clean_text,
            "paragraphs": self.paragraphs,
            "lines": self.lines,
            "uncertain_spans": self.uncertain_spans,
            "mean_confidence": round(self.mean_confidence, 4),
        }


def normalize_line_text(text: str) -> str:
    """Normalize spacing and punctuation artifacts without altering valid terms."""
    cleaned = MULTISPACE_RE.sub(" ", text).strip()
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", cleaned)
    return cleaned


def assemble_nlp_text(recognized_lines: list[dict[str, Any]]) -> NLPOutput:
    """Convert ordered HTR line dicts into clean NLP-ready paragraphs and text."""
    active_lines = [ln for ln in recognized_lines if not ln.get("strike") and ln.get("text", "").strip()]
    if not active_lines:
        return NLPOutput(
            clean_text="",
            paragraphs=[],
            lines=[],
            uncertain_spans=[],
            mean_confidence=0.0,
        )

    paragraphs: list[str] = []
    current_buf: list[str] = []
    uncertain_spans: list[dict[str, Any]] = []
    confs: list[float] = []

    prev_y2: int | None = None
    prev_h: int | None = None

    for ln in active_lines:
        text = normalize_line_text(ln["text"])
        if not text:
            continue

        conf = float(ln.get("combined_conf", 0.0))
        confs.append(conf)
        if ln.get("needs_review"):
            uncertain_spans.append(
                {
                    "line_id": ln["line_id"],
                    "text": text,
                    "trocr_text": ln.get("trocr_text", ""),
                    "easyocr_text": ln.get("easyocr_text", ""),
                    "confidence": round(conf, 4),
                    "crop_path": ln.get("crop_path", ""),
                }
            )

        bbox = ln.get("bbox", [0, 0, 0, 0])
        y1, y2 = int(bbox[1]), int(bbox[3])
        lh = max(1, y2 - y1)

        starts_new_block = False
        if LIST_PREFIX_RE.match(text):
            starts_new_block = True
        elif prev_y2 is not None and prev_h is not None:
            v_gap = y1 - prev_y2
            if v_gap > 1.3 * max(prev_h, lh):
                starts_new_block = True

        if starts_new_block and current_buf:
            paragraphs.append(" ".join(current_buf).strip())
            current_buf = []

        # De-hyphenate word split across line wraps (e.g., "soft-" + "ware" -> "software").
        if current_buf and current_buf[-1].endswith("-") and not current_buf[-1].endswith(" -"):
            current_buf[-1] = current_buf[-1][:-1] + text
        else:
            current_buf.append(text)

        prev_y2 = y2
        prev_h = lh

    if current_buf:
        paragraphs.append(" ".join(current_buf).strip())

    clean_text = "\n".join(paragraphs)
    mean_conf = sum(confs) / len(confs) if confs else 0.0

    return NLPOutput(
        clean_text=clean_text,
        paragraphs=paragraphs,
        lines=active_lines,
        uncertain_spans=uncertain_spans,
        mean_confidence=mean_conf,
    )
