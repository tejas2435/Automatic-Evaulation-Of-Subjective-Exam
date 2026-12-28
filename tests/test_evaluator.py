"""Unit tests for question paper parsing, answer alignment, contradiction penalty, and evidence gate."""

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.answer_aligner import normalize_qid, segment_answers_by_question  # noqa: E402
from src.evaluator import grade_question  # noqa: E402
from src.nli_verifier import NLIResult, verify_evidence_quote  # noqa: E402
from src.question_paper import (  # noqa: E402
    CriterionSpec,
    QuestionSpec,
    attach_answer_key,
    parse_questions_from_text,
)


class _FakeNLI:
    """Deterministic stub NLI scorer for testing grading math and evidence gate."""

    def __init__(self, mapping: dict[str, NLIResult]) -> None:
        self.mapping = mapping

    def check_criterion(self, student_answer: str, criterion_desc: str) -> NLIResult:
        return self.mapping[criterion_desc]


class TestEvaluatorPipeline(unittest.TestCase):
    """Verify question alignment, evidence gate, and non-averaging contradiction logic."""

    def test_parse_question_paper_and_diagram_flag(self) -> None:
        qp = (
            "Q.1 Explain working of 8086 pins: [8]\n"
            "(1) TEST\n(2) BHE\n"
            "Q.2 Explain minimum mode with neat diagram. (5 Marks)\n"
        )
        qs = parse_questions_from_text(qp)
        self.assertEqual(len(qs), 2)
        self.assertEqual(qs[0].question_id, "Q1")
        self.assertEqual(qs[0].max_marks, 8.0)
        self.assertFalse(qs[0].diagram_required)
        self.assertEqual(set(qs[0].sub_questions.keys()), {"1", "2"})
        self.assertTrue(qs[1].diagram_required)
        self.assertEqual(qs[1].max_marks, 5.0)

    def test_segment_answers_by_question_numbers(self) -> None:
        self.assertEqual(normalize_qid("Q. 3"), "Q3")
        pages = [
            {
                "mean_confidence": 0.85,
                "diagrams": [{"diagram_id": 0, "nlp_description": "Bathtub curve"}],
                "clean_text": (
                    "Q.1\n"
                    "(1) TEST synchronizes 8086.\n"
                    "(2) BHE enables odd memory bank.\n"
                    "[DIAGRAM 0]\n"
                    "Q.3 CR0 enables paging.\n"
                ),
            }
        ]
        aligned = segment_answers_by_question(pages, expected_qids=["Q1", "Q2", "Q3"])
        self.assertIn("Q1", aligned)
        self.assertIn("Q3", aligned)
        self.assertNotIn("Q2", aligned)
        self.assertEqual(len(aligned["Q1"].diagrams), 1)
        self.assertIn("1", aligned["Q1"].sub_answers)

    def test_contradiction_not_averaged_and_evidence_gate_enforced(self) -> None:
        q = QuestionSpec(
            question_id="Q1",
            display_id="Q.1",
            question_text="Explain 4 items",
            max_marks=4.0,
            criteria=[
                CriterionSpec("c1", "crit1", 1.0),
                CriterionSpec("c2", "crit2", 1.0),
                CriterionSpec("c3", "crit3", 1.0),
                CriterionSpec("c4", "crit4", 1.0),
            ],
        )
        ans = {
            "Q1": segment_answers_by_question(
                [
                    {
                        "mean_confidence": 0.90,
                        "diagrams": [],
                        "clean_text": "Q.1\nValid claim one. Valid claim two. Valid claim three. Wrong claim four.",
                    }
                ]
            )["Q1"]
        }
        fake_nli = _FakeNLI(
            {
                "crit1": NLIResult(0.92, 0.05, 0.03, "entailment", "Valid claim one."),
                "crit2": NLIResult(0.90, 0.06, 0.04, "entailment", "Valid claim two."),
                # crit3 gives a hallucinated quote not in OCR -> MUST BE REJECTED by evidence gate
                "crit3": NLIResult(0.88, 0.08, 0.04, "entailment", "Invented quote not in OCR"),
                # crit4 contradicts -> 0 marks AND -0.25 penalty (not averaged!)
                "crit4": NLIResult(0.05, 0.10, 0.85, "contradiction", "Wrong claim four."),
            }
        )
        graded = grade_question(q, ans["Q1"], fake_nli)  # type: ignore[arg-type]
        # 2 entailed (2.0) - 0.25 contradiction penalty = 1.75 (NOT 3/4 = 3.0)
        self.assertEqual(graded["score"], 1.75)
        self.assertEqual(graded["contradiction_penalty"], 0.25)
        self.assertIn("EVIDENCE_FAIL:c3", graded["flags"])
        self.assertIn("CONTRADICTION:c4", graded["flags"])

    def test_verify_evidence_quote_threshold(self) -> None:
        self.assertTrue(verify_evidence_quote("8086 with external hardware", "TEST is used to synchronize 8086 with external hardware."))
        self.assertFalse(verify_evidence_quote("completely fabricated text", "TEST is used to synchronize 8086."))

    def test_topic_boundary_fallback_when_margin_q_number_missed(self) -> None:
        q1 = QuestionSpec("Q1", "Q.1", "Explain 8086 pins TEST, BHE, RQ/GT, LOCK", 8.0)
        q3 = QuestionSpec("Q3", "Q.3", "Explain paging and linear-to-physical address translation using CR0/CR3", 4.0)
        pages = [
            {
                "mean_confidence": 0.82,
                "diagrams": [],
                "clean_text": (
                    "(1) TEST synchronizes 8086.\n"
                    "(2) BHE enables odd bank.\n"
                    "CRE enables processors to translate linear addresses into physical addresses by page directory and page tables."
                ),
            }
        ]
        aligned = segment_answers_by_question(pages, expected_questions=[q1, q3])
        self.assertIn("Q1", aligned)
        self.assertIn("Q3", aligned)
        self.assertTrue(aligned["Q3"].boundary_inferred)
        self.assertIn("translate linear addresses", aligned["Q3"].answer_text)

    def test_attach_answer_key_builds_per_subpart_criteria(self) -> None:
        qs = parse_questions_from_text(
            (ROOT / "data" / "question_papers" / "mpis_sample_02.txt").read_text(encoding="utf-8")
        )
        attach_answer_key(qs, ROOT / "data" / "question_papers" / "mpis_sample_02_key.txt")
        self.assertEqual(len(qs[0].criteria), 4)
        self.assertEqual(qs[0].criteria[0].sub_id, "1")
        self.assertIn("TEST", qs[0].criteria[0].desc)
        self.assertEqual(len(qs[2].criteria), 2)


if __name__ == "__main__":
    unittest.main()
