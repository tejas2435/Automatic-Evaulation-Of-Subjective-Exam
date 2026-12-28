"""Question-number segmentation and alignment between answer sheets and question paper."""

from dataclasses import dataclass, field
import re
from typing import Any, Optional

Q_HEADER_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?|Ans(?:wer)?)\.?\s*[-:]?\s*(\d+[a-zA-Z]?)\b[\s:.\-)]*(.*)$",
    re.IGNORECASE,
)
SUB_ITEM_RE = re.compile(
    r"^\s*(?:\((\d+|[a-zA-Z])\)|(\d+|[a-zA-Z])[.)])\s+(.+)$"
)
DIAGRAM_TAG_RE = re.compile(r"^\[DIAGRAM\s+(\d+)\]$", re.IGNORECASE)
STOPWORDS = {
    "what", "when", "where", "which", "with", "from", "that", "this", "these",
    "those", "into", "using", "explain", "define", "write", "note", "following",
    "working", "neat", "diagram", "answer", "question", "describe", "compare",
}


@dataclass
class AlignedAnswer:
    """Student's stitched answer and diagrams mapped to a single question_id."""

    question_id: str
    answer_text: str
    sub_answers: dict[str, str] = field(default_factory=dict)
    diagrams: list[dict[str, Any]] = field(default_factory=list)
    found_marker: bool = True
    boundary_inferred: bool = False
    mean_ocr_conf: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "answer_text": self.answer_text,
            "sub_answers": self.sub_answers,
            "diagrams": self.diagrams,
            "found_marker": self.found_marker,
            "boundary_inferred": self.boundary_inferred,
            "mean_ocr_conf": round(self.mean_ocr_conf, 4),
        }


def normalize_qid(raw: str) -> str:
    """Normalize question IDs ('Q.1', 'Q 1', 'Ans 1', '1') to canonical 'Q1'."""
    cleaned = re.sub(r"^(?:question|ans(?:wer)?|q)\.?\s*[-:]?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[^0-9a-zA-Z]", "", cleaned).upper()
    return f"Q{cleaned}" if cleaned else "Q_UNKNOWN"


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9/]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in STOPWORDS}


def _infer_missing_question_splits(
    buckets: dict[str, dict[str, Any]],
    expected_questions: list[Any],
) -> None:
    """Split trailing lines into an unmatched later question if topic keywords clearly shift."""
    if not expected_questions:
        return

    ordered = [(normalize_qid(q.question_id), _keywords(q.question_text)) for q in expected_questions]
    q_kw_map = dict(ordered)

    for idx, (qid, target_kws) in enumerate(ordered):
        if qid in buckets or not target_kws:
            continue
        # Look only inside earlier questions that were populated before qid.
        for prev_qid, _ in ordered[:idx]:
            if prev_qid not in buckets:
                continue
            prev_lines: list[str] = buckets[prev_qid]["lines"]
            prev_kws = q_kw_map.get(prev_qid, set())
            split_at: Optional[int] = None
            for li, line in enumerate(prev_lines):
                line_kws = _keywords(line)
                target_hits = len(line_kws & target_kws)
                prev_hits = len(line_kws & prev_kws)
                if target_hits >= 2 and target_hits > prev_hits:
                    split_at = li
                    break

            if split_at is not None and split_at > 0:
                moved_lines = prev_lines[split_at:]
                buckets[prev_qid]["lines"] = prev_lines[:split_at]
                # Recompute sub_answers cleanly for previous bucket and new bucket
                buckets[prev_qid]["sub_answers"] = _extract_sub_answers(buckets[prev_qid]["lines"])
                buckets[qid] = {
                    "lines": moved_lines,
                    "sub_answers": _extract_sub_answers(moved_lines),
                    "diagrams": [],
                    "found_marker": False,
                    "boundary_inferred": True,
                    "confs": list(buckets[prev_qid]["confs"]),
                }
                break


def _extract_sub_answers(lines: list[str]) -> dict[str, str]:
    subs: dict[str, str] = {}
    for line in lines:
        sub_m = SUB_ITEM_RE.match(line)
        if sub_m:
            sid = (sub_m.group(1) or sub_m.group(2)).strip().lower()
            stext = sub_m.group(3).strip()
            subs[sid] = f"{subs.get(sid, '')} {stext}".strip()
    return subs


def segment_answers_by_question(
    page_results: list[dict[str, Any]],
    expected_qids: Optional[list[str]] = None,
    expected_questions: Optional[list[Any]] = None,
) -> dict[str, AlignedAnswer]:
    """Segment extracted answer-sheet text across pages by question number."""
    if expected_questions and not expected_qids:
        expected_qids = [q.question_id for q in expected_questions]
    ordered_qids = [normalize_qid(q) for q in (expected_qids or [])]
    buckets: dict[str, dict[str, Any]] = {}
    current_qid: Optional[str] = None
    fallback_first_qid = ordered_qids[0] if ordered_qids else "Q1"

    def _ensure_bucket(qid: str, found_marker: bool) -> dict[str, Any]:
        if qid not in buckets:
            buckets[qid] = {
                "lines": [],
                "sub_answers": {},
                "diagrams": [],
                "found_marker": found_marker,
                "boundary_inferred": False,
                "confs": [],
            }
        elif found_marker:
            buckets[qid]["found_marker"] = True
        return buckets[qid]

    for page in page_results:
        page_conf = float(page.get("mean_confidence", 0.0))
        page_diagrams = {int(d["diagram_id"]): d for d in page.get("diagrams", []) if "diagram_id" in d}

        for raw_line in page.get("clean_text", "").splitlines():
            line = raw_line.strip()
            if not line:
                continue

            diag_m = DIAGRAM_TAG_RE.match(line)
            if diag_m:
                did = int(diag_m.group(1))
                target_qid = current_qid or fallback_first_qid
                b = _ensure_bucket(target_qid, found_marker=(current_qid is not None))
                if did in page_diagrams:
                    b["diagrams"].append(page_diagrams[did])
                continue

            q_m = Q_HEADER_RE.match(line)
            if q_m:
                q_num = q_m.group(1)
                rest = q_m.group(2).strip()
                current_qid = normalize_qid(f"Q{q_num}")
                b = _ensure_bucket(current_qid, found_marker=True)
                b["confs"].append(page_conf)
                if rest:
                    b["lines"].append(rest)
                continue

            if current_qid is None:
                current_qid = fallback_first_qid
                b = _ensure_bucket(current_qid, found_marker=False)
            else:
                b = _ensure_bucket(current_qid, found_marker=True)

            b["confs"].append(page_conf)
            b["lines"].append(line)

    for b in buckets.values():
        b["sub_answers"] = _extract_sub_answers(b["lines"])

    if expected_questions:
        _infer_missing_question_splits(buckets, expected_questions)

    aligned: dict[str, AlignedAnswer] = {}
    for qid, data in buckets.items():
        confs = data["confs"]
        aligned[qid] = AlignedAnswer(
            question_id=qid,
            answer_text="\n".join(data["lines"]).strip(),
            sub_answers=data["sub_answers"],
            diagrams=data["diagrams"],
            found_marker=bool(data["found_marker"]),
            boundary_inferred=bool(data.get("boundary_inferred", False)),
            mean_ocr_conf=(sum(confs) / len(confs)) if confs else 0.0,
        )
    return aligned
