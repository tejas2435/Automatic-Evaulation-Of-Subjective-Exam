"""NLI verification engine (MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) + evidence gate."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from rapidfuzz import fuzz
import torch

DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


@dataclass
class NLIResult:
    """Entailment / neutral / contradiction probabilities and best matched span."""

    entailment: float
    neutral: float
    contradiction: float
    label: str
    best_premise_span: str


def chunk_text_windows(text: str, max_words: int = 160, overlap: int = 30) -> list[str]:
    """Split text into overlapping word chunks and sentence spans."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    words = text.split()
    if not words:
        return []
    windows: list[str] = list(sentences)
    if len(words) <= max_words:
        windows.append(" ".join(words))
        return list(dict.fromkeys(windows))

    step = max(1, max_words - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + max_words]).strip()
        if chunk:
            windows.append(chunk)
    return list(dict.fromkeys(windows))


def verify_evidence_quote(quote: str, ocr_text: str, min_ratio: float = 90.0) -> bool:
    """Verify verbatim evidence quote exists in student OCR text (rapidfuzz >= 90)."""
    q = quote.strip()
    src = ocr_text.strip()
    if len(q) < 4 or not src:
        return False
    return max(fuzz.ratio(q, src), fuzz.partial_ratio(q, src)) >= min_ratio


NLI_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "used", "using",
    "are", "was", "were", "can", "will", "not", "all", "its", "their", "other",
    "pin", "pins", "signal", "signals", "system", "mode", "process", "processor",
}


class NLIVerifier:
    """Local mDeBERTa NLI verifier for criterion entailment & contradiction checking."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        model_cache_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        cache_root = (
            Path(model_cache_dir)
            if model_cache_dir
            else (Path(__file__).resolve().parent.parent / "models" / "huggingface")
        )
        cache_root.mkdir(parents=True, exist_ok=True)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=str(cache_root), local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, cache_dir=str(cache_root), local_files_only=True
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_root))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, cache_dir=str(cache_root)
            )

        self.model = self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}

    @torch.inference_mode()
    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Compute entailment, neutral, contradiction probabilities for (premise, hypothesis)."""
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits[0].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

        out = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
        for idx, prob in enumerate(probs):
            lbl = self.id2label.get(idx, "")
            if "entail" in lbl:
                out["entailment"] = float(prob)
            elif "contradict" in lbl:
                out["contradiction"] = float(prob)
            elif "neutral" in lbl:
                out["neutral"] = float(prob)
        return out

    def check_criterion(self, student_answer: str, criterion_desc: str) -> NLIResult:
        """Evaluate student answer chunks against a criterion hypothesis.

        Contradiction is only checked against the full answer or topically
        overlapping sentences so unrelated sub-answers (e.g. BHE vs LOCK) never
        trigger false cross-topic contradictions.
        """
        chunks = chunk_text_windows(student_answer)
        if not chunks:
            return NLIResult(0.0, 1.0, 0.0, "neutral", "")

        crit_terms = {
            t
            for t in re.findall(r"[A-Za-z0-9/]+", criterion_desc.lower())
            if len(t) >= 3 and t not in NLI_STOPWORDS
        }

        # Filter to chunks that actually discuss the criterion's key subject terms
        # (prefer chunks with highest term overlap so unrelated sub-answers don't cross-contaminate).
        scored_chunks = []
        for chunk in chunks:
            chunk_terms = set(re.findall(r"[A-Za-z0-9/]+", chunk.lower()))
            overlap = len(crit_terms & chunk_terms)
            scored_chunks.append((overlap, chunk))
        max_overlap = max((ov for ov, _ in scored_chunks), default=0)
        relevant_chunks = (
            [ch for ov, ch in scored_chunks if ov >= max(1, max_overlap)]
            if max_overlap > 0
            else chunks
        )

        best_ent = -1.0
        best_ent_span = relevant_chunks[0]
        max_con = 0.0
        best_con_span = relevant_chunks[0]
        best_neu = 0.0

        for chunk in relevant_chunks:
            scores = self.score_pair(premise=chunk, hypothesis=criterion_desc)
            if scores["entailment"] > best_ent:
                best_ent = scores["entailment"]
                best_ent_span = chunk
                best_neu = scores["neutral"]

            if scores["contradiction"] > max_con:
                max_con = scores["contradiction"]
                best_con_span = chunk

        # Contradiction is tracked independently and never averaged with entailment.
        if max_con >= 0.60 and max_con > best_ent:
            label = "contradiction"
            span = best_con_span
        elif best_ent >= 0.55 and best_ent > max_con:
            label = "entailment"
            span = best_ent_span
        else:
            label = "neutral"
            span = best_ent_span

        return NLIResult(
            entailment=round(max(0.0, best_ent), 4),
            neutral=round(best_neu, 4),
            contradiction=round(max_con, 4),
            label=label,
            best_premise_span=span,
        )
