# Handwritten Subjective Answers to NLP Text & Evaluation

High-accuracy ML pipeline converting photographed or scanned handwritten answer sheets into clean, structured NLP-ready text and criterion-grounded evaluation reports.

## Architecture
1. **Handwriting-Preserving Preprocessing (`src/preprocess.py`)**:
   - Low-res upscaling (`min_width=1000`)
   - Channel-selective highlighter suppression (yellow/green/pink)
   - Flat-field illumination normalization + CLAHE + HoughLines deskew
   - Stroke-preserving horizontal ruled-line removal
2. **Context-Aware Vision-Language HTR (`src/vlm_ocr.py`, default `--backend vlm`)**:
   - `Qwen/Qwen2-VL-2B-Instruct` quantized to 4-bit NF4 via `bitsandbytes` (fits 4 GB GTX 1650 VRAM)
   - Gap-aligned 4-band horizontal tiling (`_find_band_splits`) with `rapidfuzz` overlap deduplication
   - Deterministic decoding (`do_sample=False`) + token probability confidence
3. **Diagram Isolation & Diagram-to-NLP (`src/detect_lines.py`, `src/vlm_ocr.py`)**:
   - Axis-anchored and scale-aware diagram cropping + structured diagram descriptions
4. **Line-Level TrOCR + LoRA Fallback (`src/detect_lines.py`, `src/recognize_htr.py`, `--backend trocr`)**:
   - EasyOCR CRAFT line detection + `microsoft/trocr-base-handwritten` (FP16)
   - Custom LoRA fine-tuning via `src/train_lora.py` and CER/WER benchmarking via `src/eval_cer.py`
5. **Question-Paper Alignment & NLI Evaluation (`src/question_paper.py`, `src/answer_aligner.py`, `src/nli_verifier.py`, `src/evaluator.py`)**:
   - Parses `.pdf`, `.txt`, `.json`, or image question papers and optional `--answer-key`
   - Aligns answers by question numbers (`Q.1`, `Q.3`, `(1)-(4)`) with topic-boundary fallback
   - Evaluates criteria using `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` + `rapidfuzz >= 90` evidence gate

## Setup & Usage
Model weights are excluded from Git via `.gitignore` and auto-download into `models/` on first run.

```powershell
cd handwriting_to_nlp
py -m pip install -r requirements.txt

# 1. Transcribe a handwritten sheet to clean NLP text + JSON
py -m src.pipeline data/raw_images/sample_01.jpg --output-dir outputs

# 2. Evaluate handwritten answer sheet(s) against a question paper & answer key
py -m src.evaluate_cli --question-paper data/question_papers/mpis_sample_02.txt --answer-key data/question_papers/mpis_sample_02_key.txt --answers data/raw_images/sample_02.jpg --output-dir outputs/eval_sample_02

# 3. Run unit tests
py tests/test_pipeline.py -v
py tests/test_evaluator.py -v
```
