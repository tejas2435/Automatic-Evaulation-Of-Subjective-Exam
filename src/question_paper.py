"""Question paper parser (PDF / Image / TXT / JSON) and key-point rubric builder."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Optional

from src.answer_aligner import normalize_qid

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DIAGRAM_WORDS_RE = re.compile(
    r"\b(?:draw|sketch|diagram|plot|neat\s+sketch|block\s+diagram|architecture|flowchart|curve|graph)\b",
    re.IGNORECASE,
)
MARKS_RE = re.compile(
    r"(?:\[|\()\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?\s*(?:\]|\))\s*$",
    re.IGNORECASE,
)
QUESTION_LINE_RE = re.compile(
    r"^\s*(?:Q\.?\s*(\d+[a-zA-Z]?)|(\d+)\s*[.)])\s+(.+)$",
    re.IGNORECASE,
)
SUBPART_LINE_RE = re.compile(
    r"^\s*(?:\((\d+|[a-zA-Z])\)|(\d+|[a-zA-Z])[.)])\s+(.+)$"
)


@dataclass
class CriterionSpec:
    """Single grading point derived from question paper or rubric JSON."""

    id: str
    desc: str
    marks: float
    sub_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "desc": self.desc,
            "marks": round(self.marks, 3),
            "sub_id": self.sub_id,
        }


@dataclass
class QuestionSpec:
    """Structured representation of a question from an uploaded question paper."""

    question_id: str  # Normalized, e.g. "Q1"
    display_id: str  # As written, e.g. "Q.1"
    question_text: str
    max_marks: float
    marks_inferred: bool = False
    diagram_required: bool = False
    sub_questions: dict[str, str] = field(default_factory=dict)
    criteria: list[CriterionSpec] = field(default_factory=list)
    model_answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "display_id": self.display_id,
            "question_text": self.question_text,
            "max_marks": round(self.max_marks, 3),
            "marks_inferred": self.marks_inferred,
            "diagram_required": self.diagram_required,
            "sub_questions": self.sub_questions,
            "criteria": [c.to_dict() for c in self.criteria],
            "model_answer": self.model_answer,
        }


def _extract_json_block(raw: str) -> Any:
    """Parse JSON from model output without allowing unstripped markdown wrappers."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    start_arr = cleaned.find("[")
    if start_arr != -1 and (start == -1 or start_arr < start):
        start = start_arr
    if start > 0:
        cleaned = cleaned[start:]
    return json.loads(cleaned)


def _extract_text_from_pdf(pdf_path: Path, vlm: Optional[Any] = None) -> str:
    """Extract question paper text from PDF using pdfplumber/pypdf, falling back to VLM."""
    text_parts: list[str] = []
    try:
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_parts.append(t.strip())
    except Exception:
        pass

    if not text_parts:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(pdf_path))
            for page in reader.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_parts.append(t.strip())
        except Exception:
            pass

    combined = "\n".join(text_parts).strip()
    if combined:
        return combined

    # Scanned image PDF fallback
    if vlm is not None:
        try:
            import pypdfium2 as pdfium
            import numpy as np

            doc = pdfium.PdfDocument(str(pdf_path))
            pages_txt: list[str] = []
            for page in doc:
                pil_img = page.render(scale=2).to_pil()
                bgr = np.array(pil_img)[:, :, ::-1].copy()
                pages_txt.append(vlm.transcribe_page_tiled(bgr, num_bands=3)["text"])
            return "\n".join(pages_txt).strip()
        except Exception:
            pass

    raise ValueError(f"Could not extract text from PDF question paper: {pdf_path}")


def _extract_text_from_image(img_path: Path, vlm: Any) -> str:
    """Extract question paper text from an uploaded image using VLM OCR."""
    import cv2

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read question paper image: {img_path}")
    if img.shape[1] < 1000:
        scale = min(2.5, 1000.0 / float(img.shape[1]))
        img = cv2.resize(
            img,
            (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    prompt = (
        "Read the printed or handwritten question paper accurately from top to bottom. "
        "Preserve question numbers (Q.1, Q.2, ...), sub-parts ((1), (a), ...), and marks in brackets."
    )
    res = vlm.transcribe_page_tiled(img, num_bands=3, prompt=prompt)
    return res["text"]


def parse_questions_from_text(raw_text: str, default_marks: float = 5.0) -> list[QuestionSpec]:
    """Parse raw question paper text into structured QuestionSpec entries."""
    questions: list[QuestionSpec] = []
    current: Optional[QuestionSpec] = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        q_match = QUESTION_LINE_RE.match(line)
        if q_match:
            q_num = q_match.group(1) or q_match.group(2)
            body = q_match.group(3).strip()
            marks_val = default_marks
            inferred = True
            m_match = MARKS_RE.search(body)
            if m_match:
                marks_val = float(m_match.group(1))
                inferred = False
                body = body[: m_match.start()].strip()

            qid = normalize_qid(f"Q{q_num}")
            current = QuestionSpec(
                question_id=qid,
                display_id=f"Q.{q_num}",
                question_text=body,
                max_marks=marks_val,
                marks_inferred=inferred,
                diagram_required=bool(DIAGRAM_WORDS_RE.search(body)),
            )
            questions.append(current)
            continue

        if current is not None:
            sub_match = SUBPART_LINE_RE.match(line)
            if sub_match:
                sub_id = (sub_match.group(1) or sub_match.group(2)).strip().lower()
                sub_text = sub_match.group(3).strip()
                m_match = MARKS_RE.search(sub_text)
                if m_match:
                    sub_text = sub_text[: m_match.start()].strip()
                current.sub_questions[sub_id] = sub_text
                current.question_text = f"{current.question_text}\n({sub_id}) {sub_text}".strip()
            else:
                # Continuation line of the current question
                m_match = MARKS_RE.search(line)
                if m_match and current.marks_inferred:
                    current.max_marks = float(m_match.group(1))
                    current.marks_inferred = False
                    line = line[: m_match.start()].strip()
                if line:
                    current.question_text = f"{current.question_text} {line}".strip()

            if DIAGRAM_WORDS_RE.search(current.question_text):
                current.diagram_required = True

    return questions


def _derive_criteria_for_question(
    q: QuestionSpec,
    vlm: Optional[Any] = None,
) -> list[CriterionSpec]:
    """Build criterion breakdown from rubric/answer-key text without hallucinating facts."""
    if q.criteria:
        return q.criteria

    # If a verified model_answer was loaded (e.g. from answer_key), split it into factual criteria.
    if q.model_answer.strip():
        lines = [ln.strip() for ln in q.model_answer.splitlines() if ln.strip()]
        sub_criteria: list[CriterionSpec] = []
        for idx, ln in enumerate(lines):
            sm = SUBPART_LINE_RE.match(ln)
            if sm:
                sid = (sm.group(1) or sm.group(2)).strip().lower()
                sub_criteria.append(
                    CriterionSpec(id=f"c_{sid}", desc=sm.group(3).strip(), marks=1.0, sub_id=sid)
                )
            else:
                # Split paragraph into factual sentences
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
                for s in sents:
                    sub_criteria.append(
                        CriterionSpec(id=f"c{len(sub_criteria) + 1}", desc=s, marks=1.0)
                    )
        if sub_criteria:
            per = round(q.max_marks / len(sub_criteria), 2)
            for c in sub_criteria:
                c.marks = per
            return sub_criteria

    # Without an explicit answer key, stay strictly grounded in the question text itself
    # (never hallucinate technical definitions).
    if q.sub_questions:
        per = round(q.max_marks / len(q.sub_questions), 2)
        return [
            CriterionSpec(
                id=f"c_{sid}",
                desc=stext,
                marks=per,
                sub_id=sid,
            )
            for sid, stext in q.sub_questions.items()
        ]
    return [CriterionSpec(id="c1", desc=q.question_text, marks=q.max_marks)]


def attach_answer_key(
    questions: list[QuestionSpec],
    answer_key_path: str | Path,
    vlm: Optional[Any] = None,
) -> list[QuestionSpec]:
    """Load reference answers / marking key (.txt, .pdf, .json, or image) onto QuestionSpecs."""
    ak_path = Path(answer_key_path)
    if not ak_path.exists():
        raise FileNotFoundError(f"Answer key not found: {ak_path}")

    ext = ak_path.suffix.lower()
    if ext == ".json":
        raw = json.loads(ak_path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("questions", [raw])
        by_qid = {normalize_qid(e["question_id"]): e for e in entries}
        for q in questions:
            entry = by_qid.get(q.question_id)
            if not entry:
                continue
            if entry.get("model_answer"):
                q.model_answer = str(entry["model_answer"]).strip()
            if entry.get("criteria"):
                q.criteria = [
                    CriterionSpec(
                        id=c["id"],
                        desc=c["desc"],
                        marks=float(c["marks"]),
                        sub_id=c.get("sub_id"),
                    )
                    for c in entry["criteria"]
                ]
            else:
                q.criteria = []
                q.criteria = _derive_criteria_for_question(q, vlm=vlm)
        return questions

    if ext == ".pdf":
        raw_text = _extract_text_from_pdf(ak_path, vlm=vlm)
    elif ext in IMAGE_EXTS:
        if vlm is None:
            raise ValueError("VLM instance required to read an image answer key")
        raw_text = _extract_text_from_image(ak_path, vlm=vlm)
    else:
        raw_text = ak_path.read_text(encoding="utf-8")

    # Parse Q.1 / Q.3 blocks from the reference key text
    key_blocks: dict[str, list[str]] = {}
    cur_qid: Optional[str] = None
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        qm = re.match(r"^\s*(?:Q(?:uestion)?|Ans(?:wer)?)\.?\s*[-:]?\s*(\d+[a-zA-Z]?)\b[\s:.\-)]*(.*)$", line, re.IGNORECASE)
        if qm:
            cur_qid = normalize_qid(f"Q{qm.group(1)}")
            key_blocks.setdefault(cur_qid, [])
            if qm.group(2).strip():
                key_blocks[cur_qid].append(qm.group(2).strip())
        elif cur_qid is not None:
            key_blocks[cur_qid].append(line)

    for q in questions:
        lines = key_blocks.get(q.question_id)
        if lines:
            q.model_answer = "\n".join(lines).strip()
            q.criteria = []
            q.criteria = _derive_criteria_for_question(q, vlm=vlm)
    return questions


def load_question_paper(
    path: str | Path,
    vlm: Optional[Any] = None,
    default_marks: float = 5.0,
    derive_criteria: bool = True,
) -> list[QuestionSpec]:
    """Load and parse a question paper from JSON, TXT/MD, PDF, or Image."""
    qp_path = Path(path)
    if not qp_path.exists():
        raise FileNotFoundError(f"Question paper not found: {qp_path}")

    ext = qp_path.suffix.lower()
    if ext == ".json":
        raw = json.loads(qp_path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("questions", [raw])
        specs: list[QuestionSpec] = []
        for item in entries:
            qid = normalize_qid(item["question_id"])
            criteria = [
                CriterionSpec(
                    id=c["id"],
                    desc=c["desc"],
                    marks=float(c["marks"]),
                    sub_id=c.get("sub_id"),
                )
                for c in item.get("criteria", [])
            ]
            q = QuestionSpec(
                question_id=qid,
                display_id=item.get("display_id", qid),
                question_text=item.get("question_text", item.get("model_answer", "")),
                max_marks=float(item["max_marks"]),
                marks_inferred=False,
                diagram_required=bool(item.get("diagram_required", False)),
                sub_questions=item.get("sub_questions", {}),
                criteria=criteria,
                model_answer=item.get("model_answer", ""),
            )
            if derive_criteria and not q.criteria:
                q.criteria = _derive_criteria_for_question(q, vlm=vlm)
            specs.append(q)
        return specs

    if ext == ".pdf":
        raw_text = _extract_text_from_pdf(qp_path, vlm=vlm)
    elif ext in IMAGE_EXTS:
        if vlm is None:
            raise ValueError("VLM instance is required to parse an image question paper")
        raw_text = _extract_text_from_image(qp_path, vlm=vlm)
    else:
        raw_text = qp_path.read_text(encoding="utf-8")

    questions = parse_questions_from_text(raw_text, default_marks=default_marks)
    if derive_criteria:
        for q in questions:
            q.criteria = _derive_criteria_for_question(q, vlm=vlm)
    return questions
