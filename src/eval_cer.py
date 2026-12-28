"""Character Error Rate (CER) and Word Error Rate (WER) benchmark on collected crops."""

import argparse
import json
from pathlib import Path
from typing import Optional

from jiwer import cer, wer

from src.recognize_htr import HandwritingRecognizer


def evaluate_jsonl(
    dataset_jsonl: str | Path,
    lora_adapter_dir: Optional[str] = None,
) -> dict[str, float | int]:
    """Evaluate CER and WER on a JSONL file of {crop_path, text} ground-truth pairs."""
    records = [
        json.loads(line)
        for line in Path(dataset_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No records found in {dataset_jsonl}")

    htr = HandwritingRecognizer(lora_adapter_dir=lora_adapter_dir)
    refs: list[str] = []
    hyps: list[str] = []
    trocr_hyps: list[str] = []

    for idx, rec in enumerate(records):
        res = htr.recognize_line(
            line_id=idx,
            bbox=[0, 0, 0, 0],
            crop_path=rec["crop_path"],
        )
        refs.append(rec["text"].strip())
        hyps.append(res.text.strip())
        trocr_hyps.append(res.trocr_text.strip())

    return {
        "samples": len(refs),
        "ensemble_cer": round(float(cer(refs, hyps)), 4),
        "ensemble_wer": round(float(wer(refs, hyps)), 4),
        "trocr_cer": round(float(cer(refs, trocr_hyps)), 4),
        "trocr_wer": round(float(wer(refs, trocr_hyps)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CER/WER on handwritten line dataset.")
    parser.add_argument("dataset_jsonl", help="Path to JSONL with crop_path and text keys")
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter checkpoint")
    args = parser.parse_args()

    metrics = evaluate_jsonl(args.dataset_jsonl, lora_adapter_dir=args.lora_dir)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
