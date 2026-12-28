"""CLI entrypoint for Question Paper + Answer Sheet evaluation."""

import argparse
import json
from pathlib import Path

from src.evaluator import evaluate_exam


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate handwritten subjective answer sheets against an uploaded question paper."
    )
    parser.add_argument(
        "--question-paper",
        required=True,
        help="Path to question paper (.pdf, .txt, .json, or image .jpg/.png)",
    )
    parser.add_argument(
        "--answers",
        nargs="+",
        required=True,
        help="One or more scanned handwritten answer-sheet image paths in page order",
    )
    parser.add_argument(
        "--answer-key",
        default=None,
        help="Optional reference answer key / rubric (.txt, .pdf, .json, or image)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write evaluation_result.json and intermediate OCR outputs",
    )
    parser.add_argument(
        "--default-marks",
        type=float,
        default=5.0,
        help="Fallback marks per question when question paper omits marks",
    )
    args = parser.parse_args()

    report = evaluate_exam(
        question_paper_path=args.question_paper,
        answer_sheet_paths=args.answers,
        output_dir=args.output_dir,
        answer_key_path=args.answer_key,
        default_marks=args.default_marks,
    )
    print(
        f"Total: {report['total_score']}/{report['max_total']} ({report['percentage']}%) | "
        f"Confidence: {report['confidence']:.3f}"
    )
    for q in report["questions"]:
        print(f"  {q['display_id']}: {q['score']}/{q['max_marks']} flags={q['flags']}")
    print(f"Saved: {Path(args.output_dir) / 'evaluation_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
