"""LoRA fine-tuning script for TrOCR on collected handwritten line crops (GTX 1650 4GB safe).

Expects a JSONL file where each line has:
  {"crop_path": "path/to/line.jpg", "text": "ground truth transcription"}
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.recognize_htr import resize_for_trocr


class HandwrittenLineDataset(Dataset):
    """PyTorch dataset loading cropped handwritten line images and target strings."""

    def __init__(self, jsonl_path: str | Path, processor: Any, max_target_len: int = 64) -> None:
        self.samples = [
            json.loads(line)
            for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.processor = processor
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.samples[idx]
        img = cv2.imread(item["crop_path"])
        if img is None:
            raise FileNotFoundError(f"Missing crop: {item['crop_path']}")
        resized = resize_for_trocr(img, target_height=100, max_width=600)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pixel_values = self.processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            item["text"],
            padding="max_length",
            max_length=self.max_target_len,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def train_trocr_lora(
    train_jsonl: str | Path,
    val_jsonl: str | Path | None = None,
    output_dir: str | Path = "checkpoints/trocr_lora",
    base_model: str = "microsoft/trocr-base-handwritten",
    epochs: int = 10,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 3e-4,
) -> Path:
    """Fine-tune TrOCR decoder attention projections using LoRA on CUDA FP16."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor, VisionEncoderDecoderModel

    hf_dir = Path(__file__).resolve().parent.parent / "models" / "huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)

    processor = TrOCRProcessor.from_pretrained(base_model, cache_dir=str(hf_dir))
    model = VisionEncoderDecoderModel.from_pretrained(base_model, cache_dir=str(hf_dir))
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = HandwrittenLineDataset(train_jsonl, processor)
    val_ds = HandwrittenLineDataset(val_jsonl, processor) if val_jsonl else None

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()

    args = Seq2SeqTrainingArguments(
        output_dir=str(out_path),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        fp16=use_cuda,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds is not None else "no",
        predict_with_generate=True,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()
    model.save_pretrained(str(out_path))
    processor.save_pretrained(str(out_path))
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA fine-tune TrOCR on custom handwritten crops.")
    parser.add_argument("train_jsonl", help="Path to training JSONL ({crop_path, text})")
    parser.add_argument("--val-jsonl", default=None, help="Optional validation JSONL")
    parser.add_argument("--output-dir", default="checkpoints/trocr_lora", help="Where to save LoRA adapter")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    saved = train_trocr_lora(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )
    print(f"Saved LoRA adapter to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
