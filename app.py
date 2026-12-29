"""Gradio Web UI for Handwritten Answer-Sheet Transcription & Question-Paper Evaluation.

Run locally:
  py app.py
Run on Google Colab (free T4 GPU) with a public shareable URL:
  python app.py --share --vlm-model Qwen/Qwen2.5-VL-7B-Instruct
"""

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any, Optional

import gradio as gr
import torch

from src.evaluator import evaluate_exam
from src.nli_verifier import DEFAULT_NLI_MODEL, NLIVerifier
from src.pipeline import extract_nlp_text
from src.vlm_ocr import ContextAwareVLMOCR, DEFAULT_VLM_MODEL

_CACHE: dict[str, dict[str, Any]] = {"vlm": {}, "nli": {}}

MODEL_CHOICES = [
    "Qwen/Qwen2-VL-2B-Instruct",
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
]


def _default_model_for_gpu() -> str:
    if torch.cuda.is_available():
        free_gb = torch.cuda.mem_get_info(0)[0] / 1e9
        if free_gb >= 8.0:
            return "Qwen/Qwen2.5-VL-7B-Instruct"
    return DEFAULT_VLM_MODEL


def _get_vlm(model_name: str) -> ContextAwareVLMOCR:
    if model_name not in _CACHE["vlm"]:
        _CACHE["vlm"][model_name] = ContextAwareVLMOCR(model_name=model_name)
    return _CACHE["vlm"][model_name]


def _get_nli(model_name: str = DEFAULT_NLI_MODEL) -> NLIVerifier:
    if model_name not in _CACHE["nli"]:
        _CACHE["nli"][model_name] = NLIVerifier(model_name=model_name)
    return _CACHE["nli"][model_name]


def run_transcription_ui(image_path: Optional[str], vlm_model: str):
    """Transcribe a single handwritten sheet and isolate diagrams."""
    if not image_path:
        raise gr.Error("Please upload a handwritten answer-sheet image.")

    work_dir = Path(tempfile.mkdtemp(prefix="htr_ui_"))
    vlm = _get_vlm(vlm_model)
    res = extract_nlp_text(
        image_path=image_path,
        output_dir=work_dir,
        backend="vlm",
        vlm_model=vlm_model,
        recognizer=vlm,
    )

    stem = Path(image_path).stem
    debug_img = work_dir / f"{stem}_debug.jpg"
    debug_out = str(debug_img) if debug_img.exists() else image_path
    diag_gallery = [
        (d["crop_path"], f"Diagram {d['diagram_id']} (conf={d.get('confidence', 'n/a')})")
        for d in res.get("diagrams", [])
        if d.get("crop_path") and Path(d["crop_path"]).exists()
    ]
    meta = {
        "device": res["device"],
        "model": res["model"],
        "mean_confidence": res["mean_confidence"],
        "preprocessing": res["preprocessing"],
        "diagrams_count": len(res.get("diagrams", [])),
    }
    return res["clean_text"], debug_out, diag_gallery, json.dumps(meta, indent=2)


def _format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### Total Score: **{report['total_score']} / {report['max_total']} ({report['percentage']}%)**",
        f"**Overall Confidence:** `{report['confidence']}` | **OCR Model:** `{report['models']['ocr_vlm']}`",
        "",
    ]
    for q in report["questions"]:
        flags = ", ".join(q["flags"]) if q["flags"] else "None"
        lines.append(f"#### {q['display_id']} — {q['score']} / {q['max_marks']} (Flags: `{flags}`)")
        if q.get("student_answer"):
            lines.append(f"**Aligned Student Answer:**\n```text\n{q['student_answer']}\n```")
        for c in q["criteria"]:
            lines.append(
                f"- **{c['id']}** (`{c['status']}`, **{c['marks_awarded']}/{c['marks_possible']}** | "
                f"entailment=`{c['nli_entailment']}`, contradiction=`{c['nli_contradiction']}`): {c['desc']}"
            )
            if c.get("evidence_quote"):
                lines.append(f"  - *Evidence:* \"{c['evidence_quote']}\"")
        lines.append("")
    return "\n".join(lines)


def run_evaluation_ui(
    qp_file: Optional[str],
    qp_text: str,
    ak_file: Optional[str],
    ak_text: str,
    answer_files: Optional[list[str]],
    vlm_model: str,
):
    """Evaluate one or more answer-sheet images against a question paper + optional key."""
    if not qp_file and not qp_text.strip():
        raise gr.Error("Upload a Question Paper file or paste Question Paper text.")
    if not answer_files:
        raise gr.Error("Upload at least one Answer Sheet image.")

    work_dir = Path(tempfile.mkdtemp(prefix="eval_ui_"))
    if qp_file:
        qp_path = Path(qp_file)
    else:
        qp_path = work_dir / "question_paper.txt"
        qp_path.write_text(qp_text.strip(), encoding="utf-8")

    ak_path: Optional[Path] = None
    if ak_file:
        ak_path = Path(ak_file)
    elif ak_text.strip():
        ak_path = work_dir / "answer_key.txt"
        ak_path.write_text(ak_text.strip(), encoding="utf-8")

    vlm = _get_vlm(vlm_model)
    nli = _get_nli()
    report = evaluate_exam(
        question_paper_path=qp_path,
        answer_sheet_paths=answer_files,
        output_dir=work_dir,
        answer_key_path=ak_path,
        vlm_model=vlm_model,
        vlm=vlm,
        nli=nli,
    )
    json_file = str(work_dir / "evaluation_result.json")
    return _format_eval_markdown(report), json.dumps(report, indent=2, ensure_ascii=False), json_file


def build_ui(default_vlm: Optional[str] = None) -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    chosen_default = default_vlm or _default_model_for_gpu()
    root = Path(__file__).resolve().parent
    sample_qp = root / "data" / "question_papers" / "mpis_sample_02.txt"
    sample_ak = root / "data" / "question_papers" / "mpis_sample_02_key.txt"
    sample_01 = root / "data" / "raw_images" / "sample_01.jpg"
    sample_02 = root / "data" / "raw_images" / "sample_02.jpg"

    with gr.Blocks(title="Handwritten Answer-Sheet NLP & Evaluation") as demo:
        gr.Markdown(
            "# Handwritten Subjective Answer-Sheet NLP & Evaluation\n"
            "Upload handwritten answer sheets to extract clean NLP text, isolate hand-drawn diagrams, "
            "and evaluate answers against a question paper using `Qwen-VL` + `mDeBERTa-v3` NLI."
        )

        with gr.Tab("1. Handwritten Sheet -> NLP Text & Diagrams"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="filepath", label="Handwritten Answer Sheet Image")
                    model_in1 = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=chosen_default,
                        label="VLM Model (7B recommended on 16GB Colab T4; 2B for 4GB local GPU)",
                    )
                    btn1 = gr.Button("Extract NLP Text & Diagrams", variant="primary")
                    if sample_01.exists():
                        gr.Examples(
                            examples=[[str(sample_01)], [str(sample_02)]],
                            inputs=[img_in],
                            label="Sample Sheets",
                        )
                with gr.Column(scale=2):
                    text_out = gr.Textbox(label="Clean NLP Text (with [DIAGRAM] descriptions)", lines=16)
                    with gr.Row():
                        debug_img_out = gr.Image(label="Diagram Isolation Overlay")
                        diag_gallery_out = gr.Gallery(label="Isolated Diagram Crops", columns=2)
                    meta_out = gr.Code(label="Preprocessing & Confidence Metadata", language="json")

            btn1.click(
                fn=run_transcription_ui,
                inputs=[img_in, model_in1],
                outputs=[text_out, debug_img_out, diag_gallery_out, meta_out],
            )

        with gr.Tab("2. Question Paper + Answer Sheet Evaluation"):
            with gr.Row():
                with gr.Column(scale=1):
                    qp_file_in = gr.File(label="Upload Question Paper (.pdf, .txt, .json, image)", type="filepath")
                    qp_text_in = gr.Textbox(
                        label="Or Paste Question Paper Text",
                        lines=5,
                        value=sample_qp.read_text(encoding="utf-8") if sample_qp.exists() else "",
                    )
                    ak_file_in = gr.File(label="Upload Reference Answer Key (Optional)", type="filepath")
                    ak_text_in = gr.Textbox(
                        label="Or Paste Reference Answer Key",
                        lines=5,
                        value=sample_ak.read_text(encoding="utf-8") if sample_ak.exists() else "",
                    )
                    ans_files_in = gr.File(
                        file_count="multiple",
                        type="filepath",
                        label="Upload Handwritten Answer Sheet Image(s) (in page order)",
                        value=[str(sample_02)] if sample_02.exists() else None,
                    )
                    model_in2 = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=chosen_default,
                        label="VLM Model",
                    )
                    btn2 = gr.Button("Analyze & Evaluate Answer Sheet", variant="primary")
                with gr.Column(scale=2):
                    eval_md_out = gr.Markdown(label="Evaluation Summary")
                    eval_file_out = gr.File(label="Download evaluation_result.json")
                    eval_json_out = gr.Code(label="Full Evaluation JSON", language="json")

            btn2.click(
                fn=run_evaluation_ui,
                inputs=[qp_file_in, qp_text_in, ak_file_in, ak_text_in, ans_files_in, model_in2],
                outputs=[eval_md_out, eval_json_out, eval_file_out],
            )
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Gradio Web UI for Handwritten Evaluation.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (Colab)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--vlm-model", default=None, help="Default VLM model in UI")
    args = parser.parse_args()

    demo = build_ui(default_vlm=args.vlm_model)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
