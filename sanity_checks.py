"""
sanity_checks.py
Free quality checks - errs on the side of passing (don't false-reject good answers).
"""

import json


def basic_sanity_check(prompt: str, category: str, answer: str) -> dict:
    issues = []
    stripped = (answer or "").strip()

    if len(stripped) < 3:
        issues.append("empty_or_near_empty")
        return {"passed": False, "issues": issues}

    # NER: should look like JSON (but allow markdown code block wrapping)
    if category == "ner":
        test_str = stripped
        # Strip markdown code blocks
        if test_str.startswith("```"):
            lines = test_str.split("\n")
            test_str = "\n".join(lines[1:-1]) if len(lines) > 2 else test_str
        
        if test_str.startswith("[") or test_str.startswith("{"):
            try:
                json.loads(test_str)
            except (json.JSONDecodeError, ValueError):
                # Could be incomplete JSON - only flag if clearly malformed
                if not (test_str.endswith("]") or test_str.endswith("}")):
                    issues.append("malformed_json")
        # Don't flag if not JSON - model might use different format

    # CODE: should have code signals
    if category in ("code_debugging", "code_generation"):
        has_code = (
            "def " in answer or "```" in answer or "return " in answer or
            "class " in answer or "import " in answer or "function " in answer or
            "=>" in answer or "= " in answer
        )
        if not has_code:
            issues.append("missing_code")

    # SENTIMENT: should have a sentiment label
    if category == "sentiment":
        lower_ans = answer.lower()
        has_label = any(l in lower_ans for l in 
                       ["positive", "negative", "neutral", "mixed", "sarcastic"])
        if not has_label:
            issues.append("no_sentiment_label")

    # MATH: should have numbers
    if category == "math":
        if not any(c.isdigit() for c in answer):
            issues.append("no_numbers")

    # LOGIC: shouldn't be too short
    if category == "logic":
        if len(stripped) < 20:
            issues.append("too_short")
        # STRICT: must contain the exact "Final order:" phrase we asked for
        # (not just "1st" buried in case analysis somewhere)
        lower_ans = answer.lower()
        has_final_order = "final order:" in lower_ans or "final answer:" in lower_ans
        # Also accept if the LAST line clearly states an order
        last_line = stripped.split("\n")[-1].strip()
        ends_with_order = (last_line.startswith("1st") or 
                          last_line.startswith("order:") or
                          last_line.startswith("answer:"))
        if not (has_final_order or ends_with_order):
            issues.append("no_clear_final_answer")

    # Uncertainty detection - but be careful not to false-positive
    uncertainty_phrases = [
        "i cannot answer", "i can't answer", "i'm unable to",
        "i am unable to", "i refuse to"
    ]
    if any(p in answer.lower() for p in uncertainty_phrases):
        issues.append("refused_to_answer")

    # NOTE: Removed aggressive truncation detection - it was causing false rejects

    return {"passed": len(issues) == 0, "issues": issues}