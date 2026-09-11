"""
Post-Processing & Number Bloat Mitigation Engine

Mitigates pathological generation behaviors induced by rigid Finite State Machine (FSM)
decoding in Text-to-SQL tasks. Specifically addresses the 'Number Bloat' artifact where
the regex FSM suppresses End-of-Sequence (EOS) and whitespace tokens while in numerical
states, trapping the autoregressive decoder in repeating digit loops.

Truncates predicted numbers outside string literals by matching them against numerical
entity prefixes extracted from the natural language prompt.
"""

import re
import sys
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


def normalize_sql(sql: Optional[str]) -> str:
    """
    Normalize SQL string for consistent Exact Match (EM) comparison.

    Performs:
      - Whitespace collapsing and stripping
      - Keyword and identifier lowercasing outside string literals
      - Operator spacing normalization (>=, <=, !=, =, <, >)
      - Semicolon trimming
    """
    if not sql:
        return ""
    sql = sql.strip().rstrip(";")
    parts = re.split(r"('.*?')", sql)
    result = []
    for part in parts:
        if part.startswith("'") and part.endswith("'"):
            result.append(part)
        else:
            part = part.lower()
            for op in [">=", "<=", "!=", "=", "<", ">"]:
                part = re.sub(r"\s*" + re.escape(op) + r"\s*", f" {op} ", part)
            part = re.sub(r"\s+", " ", part)
            result.append(part.strip())
    return "".join(result).strip()


def extract_prompt_question(prompt: str) -> str:
    """Extract natural language question from serialized WikiSQL prompt."""
    if not prompt:
        return ""
    match = re.search(r"Question:\s*(.+?)\s*\|", prompt)
    if match:
        return match.group(1).strip()
    return prompt.strip()


def postfix_num_bloat(pred_sql: str, question: str) -> str:
    """
    Resolve the FSM 'Number Bloat' trap.

    Replaces hallucinated or bloated number sequences in the predicted SQL
    with the exact numerical token prefix found in the question prompt.
    Only operates outside single-quoted string literals.

    Args:
        pred_sql: The raw predicted SQL string from the decoder.
        question: The natural language question text.

    Returns:
        The rectified SQL string with trimmed numeric literals.
    """
    if not pred_sql or not question:
        return pred_sql

    # Extract all numerical tokens present in the question, sorted longest first
    question_numbers = sorted(
        re.findall(r"-?\d+(?:\.\d+)?", question),
        key=len,
        reverse=True,
    )
    if not question_numbers:
        return pred_sql

    def _replace_bloated_token(match: re.Match) -> str:
        token = match.group(0)
        for q_num in question_numbers:
            # If the generated number starts with a question number but contains excess trailing digits
            if token.startswith(q_num) and len(token) > len(q_num):
                return q_num
        return token

    # Tokenize by single-quoted string literals to preserve strings like 'abc 123 def'
    parts = re.split(r"('.*?')", pred_sql)
    reconstructed = []
    for part in parts:
        if part.startswith("'") and part.endswith("'"):
            reconstructed.append(part)
        else:
            part = re.sub(r"-?\d+(?:\.\d+)?", _replace_bloated_token, part)
            reconstructed.append(part)
    return "".join(reconstructed)


def process_prediction_file(
    input_path: Path,
    output_path: Path,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Apply number bloat post-processing to a predictions JSONL file.

    Returns summary metrics comparing before vs. after Exact Match rates.
    """
    with open(input_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    total = len(records)
    em_before = 0
    em_after = 0
    mutated_count = 0
    processed_records = []

    for r in records:
        gold = r.get("gold_sql", "")
        pred = r.get("predicted_sql", "")
        prompt = r.get("prompt", "")
        question = extract_prompt_question(prompt)

        pred_fixed = postfix_num_bloat(pred, question)

        if normalize_sql(gold) == normalize_sql(pred):
            em_before += 1
        if normalize_sql(gold) == normalize_sql(pred_fixed):
            em_after += 1
        if pred_fixed != pred:
            mutated_count += 1

        record_copy = dict(r)
        record_copy["predicted_sql"] = pred_fixed
        record_copy["predicted_sql_raw"] = pred
        processed_records.append(record_copy)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in processed_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "total_samples": total,
        "mutated_samples": mutated_count,
        "em_before": em_before,
        "em_before_pct": 100 * em_before / total if total else 0.0,
        "em_after": em_after,
        "em_after_pct": 100 * em_after / total if total else 0.0,
        "em_delta": em_after - em_before,
    }

    if verbose:
        print(f"\n[Post-Processing] Processed: {input_path.name}")
        print(f"  Total samples:   {total}")
        print(f"  Number bloat fixes: {mutated_count}")
        print(f"  EM Before:       {em_before}/{total} ({stats['em_before_pct']:.2f}%)")
        print(f"  EM After:        {em_after}/{total} ({stats['em_after_pct']:.2f}%)")
        print(f"  Delta:           {stats['em_delta']:+d} ({stats['em_after_pct'] - stats['em_before_pct']:+.2f} pp)")
        print(f"  Saved to:        {output_path.name}")

    return stats


if __name__ == "__main__":
    # Self-test demonstrating number bloat truncation
    print("=" * 65)
    print("  Post-Processing Engine: Unit Demonstration")
    print("=" * 65)

    sample_question = "Which driver won round 12 in the 1998 season?"
    bloated_sql = "SELECT \"Driver\" FROM table WHERE \"Round\" = 1212 AND \"Year\" = 199898"
    gold_sql = "SELECT \"Driver\" FROM table WHERE \"Round\" = 12 AND \"Year\" = 1998"

    rectified_sql = postfix_num_bloat(bloated_sql, sample_question)
    print(f"Question:    {sample_question}")
    print(f"Bloated SQL: {bloated_sql}")
    print(f"Rectified:   {rectified_sql}")
    print(f"Matches Gold: {normalize_sql(rectified_sql) == normalize_sql(gold_sql)}")
    assert normalize_sql(rectified_sql) == normalize_sql(gold_sql), "Self-test failed!"
    print("\nSelf-test PASSED successfully.")
