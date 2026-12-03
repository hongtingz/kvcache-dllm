"""Referee scoring for GSM8K.

This module is READ ONLY per project rules (program.md rule 1).
It provides functions to extract reference and predicted answers from text
and score predictions against ground truth.
"""

import decimal
import re
from typing import Any, Dict, List, Optional, Tuple


def normalize_number(text: str) -> Optional[str]:
    """Normalize a numerical string by removing commas, dollar signs, and trailing periods."""
    if not text:
        return None
    text = text.strip().replace("$", "").replace(",", "")
    text = text.rstrip(".")

    try:
        val = decimal.Decimal(text)
        if val == val.to_integral():
            return str(int(val))
        return format(val.normalize(), "f")
    except (decimal.InvalidOperation, ValueError):
        return None


def extract_ground_truth(solution: str) -> Optional[str]:
    """Extract ground truth answer from GSM8K solution (text after '#### ')."""
    if "####" in solution:
        ans_part = solution.split("####")[-1].strip()
        # Find the first number in the answer part
        match = re.search(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", ans_part)
        if match:
            return normalize_number(match.group(0))
        return normalize_number(ans_part)
    return None


def extract_prediction(generation: str) -> Optional[str]:
    """Extract final predicted numerical answer from generated response.

    Looks for patterns:
    1. '#### <number>'
    2. 'The answer is <number>'
    3. 'the answer is: <number>'
    4. Fallback to the last number in the text.
    """
    if not generation:
        return None

    # If hidden reasoning exists (e.g. </think>), only consider text after it
    if "</think>" in generation:
        generation = generation.rsplit("</think>", 1)[-1]

    # Pattern 1: '#### <number>'
    matches = list(re.finditer(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", generation))
    if matches:
        norm = normalize_number(matches[-1].group(1))
        if norm is not None:
            return norm

    # Pattern 2: 'The answer is[:\s]*(\-?\$?\d[\d,]*(?:\.\d+)?)'
    answer_patterns = [
        r"(?:the|The)\s+[Aa]nswer\s+(?:is|equals|:)\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)",
        r"(?:the|The)\s+final\s+answer\s+(?:is|equals|:)\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)",
        r"=\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)\s*$",
    ]
    for pat in answer_patterns:
        m = list(re.finditer(pat, generation, re.IGNORECASE))
        if m:
            norm = normalize_number(m[-1].group(1))
            if norm is not None:
                return norm

    # Pattern 3: Fallback to last number in text
    all_numbers = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", generation)
    if all_numbers:
        norm = normalize_number(all_numbers[-1])
        if norm is not None:
            return norm

    return None


def is_correct(prediction_text: str, reference_text: str) -> bool:
    """Check if prediction matches ground-truth reference."""
    gt = extract_ground_truth(reference_text)
    if gt is None:
        gt = normalize_number(reference_text)
    if gt is None:
        return False

    pred = extract_prediction(prediction_text)
    if pred is None:
        return False

    try:
        return abs(float(pred) - float(gt)) < 1e-6
    except (ValueError, TypeError):
        return pred == gt


def evaluate_predictions(
    predictions: List[str],
    references: List[str],
) -> Dict[str, Any]:
    """Evaluate a list of predictions against references.

    Returns dict with accuracy, total, correct count, and per-item details.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )

    correct = 0
    details = []
    for i, (pred_text, ref_text) in enumerate(zip(predictions, references)):
        gt = extract_ground_truth(ref_text)
        if gt is None:
            gt = normalize_number(ref_text)
        pred = extract_prediction(pred_text)
        match = is_correct(pred_text, ref_text)
        if match:
            correct += 1
        details.append({
            "index": i,
            "prediction_raw": pred_text,
            "reference_raw": ref_text,
            "extracted_pred": pred,
            "extracted_gt": gt,
            "correct": match,
        })

    accuracy = (correct / len(references)) * 100.0 if references else 0.0
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(references),
        "details": details,
    }
