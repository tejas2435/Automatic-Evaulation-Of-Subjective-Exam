"""End-to-end subjective answer evaluator combining Question Paper + OCR + NLI."""

import json
from pathlib import Path
from typing import Any, Optional

from src.answer_aligner import AlignedAnswer, segment_answers_by_question
from src.nli_verifier import DEFAULT_NLI_MODEL, NLIVerifier, verify_evidence_quote
from src.pipeline import extract_nlp_text
from src.question_paper import QuestionSpec, attach_answer_key, load_question_paper
from src.vlm_ocr import ContextAwareVLMOCR, DEFAULT_VLM_MODEL


def grade_question(
    q: QuestionSpec,
    aligned: Optional[AlignedAnswer],
    nli: NLIVerifier,
) -> dict[str, Any]:
    """Grade one aligned student answer against its QuestionSpec using NLI + evidence gate."""
    flags: list[str] = []
    if aligned is None or not aligned.answer_text.strip():
        flags.append("NOT_ATTEMPTED")
        if q.diagram_required:
            flags.append("DIAGRAM_MISSING")
        return {
            "question_id": q.question_id,
            "display_id": q.display_id,
            "question_text": q.question_text,
            "student_answer": "",
            "score": 0.0,
            "max_marks": round(q.max_marks, 2),
            "criteria": [
                {
                    "id": c.id,
                    "desc": c.desc,
                    "marks_possible": round(c.marks, 2),
                    "marks_awarded": 0.0,
                    "status": "not_attempted",
                    "nli_entailment": 0.0,
                    "nli_contradiction": 0.0,
                    "evidence_quote": "",
                }
                for c in q.criteria
            ],
            "diagram_required": q.diagram_required,
            "diagram_present": False,
            "flags": flags,
            "confidence": 1.0,
        }

    diag_texts = [
        d.get("nlp_description", "").strip()
        for d in aligned.diagrams
        if d.get("nlp_description", "").strip()
    ]
    diagram_present = len(aligned.diagrams) > 0
    if q.diagram_required:
        flags.append("DIAGRAM_MANUAL_REVIEW" if diagram_present else "DIAGRAM_MISSING")

    if not aligned.found_marker:
        flags.append("QUESTION_NUMBER_INFERRED")
    if aligned.boundary_inferred:
        flags.append("BOUNDARY_INFERRED_BY_TOPIC")

    full_ocr_text = aligned.answer_text
    if diag_texts:
        full_ocr_text = (full_ocr_text + "\n" + "\n".join(diag_texts)).strip()

    raw_score = 0.0
    contradiction_penalties = 0.0
    criteria_out: list[dict[str, Any]] = []
    confs: list[float] = []

    for crit in q.criteria:
        # Target specific sub-answer when all sub-parts were cleanly numbered;
        # otherwise evaluate across all sentence chunks of aligned.answer_text.
        target_text = aligned.answer_text
        if (
            crit.sub_id
            and crit.sub_id in aligned.sub_answers
            and len(aligned.sub_answers) >= len(q.sub_questions) > 0
        ):
            target_text = aligned.sub_answers[crit.sub_id]
        elif diag_texts:
            target_text = full_ocr_text

        nli_res = nli.check_criterion(target_text, crit.desc)
        quote = nli_res.best_premise_span
        evidence_ok = verify_evidence_quote(quote, full_ocr_text, min_ratio=90.0)

        marks_awarded = 0.0
        status = "neutral"
        if nli_res.label == "entailment":
            if evidence_ok:
                marks_awarded = crit.marks
                raw_score += marks_awarded
                status = "entailed"
                confs.append(min(1.0, 0.5 * aligned.mean_ocr_conf + 0.5 * nli_res.entailment))
            else:
                status = "rejected_evidence_fail"
                flags.append(f"EVIDENCE_FAIL:{crit.id}")
                confs.append(0.35)
        elif nli_res.label == "contradiction":
            # Never average contradiction with entailment: marks_from_true - penalty.
            penalty = round(0.25 * crit.marks, 2)
            contradiction_penalties += penalty
            status = "contradiction"
            flags.append(f"CONTRADICTION:{crit.id}")
            confs.append(min(1.0, 0.5 * aligned.mean_ocr_conf + 0.5 * nli_res.contradiction))
        else:
            confs.append(min(1.0, 0.5 * aligned.mean_ocr_conf + 0.5 * (1.0 - nli_res.entailment)))

        criteria_out.append(
            {
                "id": crit.id,
                "desc": crit.desc,
                "marks_possible": round(crit.marks, 2),
                "marks_awarded": round(marks_awarded, 2),
                "status": status,
                "nli_entailment": nli_res.entailment,
                "nli_contradiction": nli_res.contradiction,
                "evidence_quote": quote if status in ("entailed", "contradiction") else "",
            }
        )

    final_score = max(0.0, min(q.max_marks, round(raw_score - contradiction_penalties, 2)))
    mean_conf = (sum(confs) / len(confs)) if confs else aligned.mean_ocr_conf

    return {
        "question_id": q.question_id,
        "display_id": q.display_id,
        "question_text": q.question_text,
        "student_answer": aligned.answer_text,
        "score": final_score,
        "max_marks": round(q.max_marks, 2),
        "contradiction_penalty": round(contradiction_penalties, 2),
        "criteria": criteria_out,
        "diagram_required": q.diagram_required,
        "diagram_present": diagram_present,
        "flags": sorted(set(flags)),
        "confidence": round(mean_conf, 4),
    }


def evaluate_exam(
    question_paper_path: str | Path,
    answer_sheet_paths: list[str | Path],
    output_dir: str | Path = "outputs",
    answer_key_path: Optional[str | Path] = None,
    vlm_model: str = DEFAULT_VLM_MODEL,
    nli_model: str = DEFAULT_NLI_MODEL,
    default_marks: float = 5.0,
    vlm: Optional[ContextAwareVLMOCR] = None,
    nli: Optional[NLIVerifier] = None,
) -> dict[str, Any]:
    """Full end-to-end exam evaluation: Question Paper + Handwritten Sheet(s) -> Graded JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vlm_engine = vlm or ContextAwareVLMOCR(model_name=vlm_model)
    questions = load_question_paper(
        question_paper_path, vlm=vlm_engine, default_marks=default_marks, derive_criteria=True
    )
    if answer_key_path is not None:
        questions = attach_answer_key(questions, answer_key_path, vlm=vlm_engine)

    page_results: list[dict[str, Any]] = []
    for ans_path in answer_sheet_paths:
        res = extract_nlp_text(
            image_path=ans_path,
            output_dir=out_dir,
            backend="vlm",
            vlm_model=vlm_model,
            recognizer=vlm_engine,
        )
        page_results.append(res)

    expected_qids = [q.question_id for q in questions]
    aligned_map = segment_answers_by_question(
        page_results, expected_qids=expected_qids, expected_questions=questions
    )

    nli_engine = nli or NLIVerifier(model_name=nli_model)
    per_question = [
        grade_question(q, aligned_map.get(q.question_id), nli_engine)
        for q in questions
    ]

    total_score = round(sum(r["score"] for r in per_question), 2)
    max_total = round(sum(r["max_marks"] for r in per_question), 2)
    pct = round((100.0 * total_score / max_total), 2) if max_total > 0 else 0.0
    overall_conf = (
        round(sum(r["confidence"] for r in per_question) / len(per_question), 4)
        if per_question
        else 0.0
    )

    unmatched_answers = [
        qid for qid in aligned_map if qid not in set(expected_qids)
    ]

    report = {
        "question_paper": str(question_paper_path),
        "answer_sheets": [str(p) for p in answer_sheet_paths],
        "models": {
            "ocr_vlm": vlm_model,
            "nli_verifier": nli_model,
        },
        "total_score": total_score,
        "max_total": max_total,
        "percentage": pct,
        "confidence": overall_conf,
        "unmatched_answer_qids": unmatched_answers,
        "questions": per_question,
    }

    report_path = out_dir / "evaluation_result.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
