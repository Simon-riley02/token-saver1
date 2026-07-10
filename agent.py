"""
agent.py
Track 1 submission: General-Purpose AI Agent.

Strategy: Bundle Qwen2.5-3B-Instruct (Q4_K_M) for zero-token local inference
on sentiment, summarization, factual, math, NER. Only use Fireworks for
code_debugging, code_generation, logic, actually lets use local only for sentiment.
"""

import os
import sys
import json
import time

from fireworks_client import FireworksClient
from category_router import classify_task, build_model_chain, should_try_local, get_max_tokens
from sanity_checks import basic_sanity_check
from local_heuristics import local_infer, local_answer_heuristic, is_local_model_available

INPUT_PATH = os.environ.get("TASKS_INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("TASKS_OUTPUT_PATH", "/output/results.json")
MAX_RUNTIME_SECONDS = 9 * 60


def build_prompt(category: str, prompt: str) -> str:
    if category == "summarization":
        return prompt
    if category == "ner":
        return (f"Output a JSON array of entities. Format: [{{\"text\":\"...\",\"type\":\"...\"}}].\n"
                f"Types: PERSON, ORGANIZATION, LOCATION, DATE, MONEY.\n"
                f"DO NOT explain. DO NOT use markdown. Output ONLY the JSON array starting with [.\n\n"
                f"{prompt}")
    if category == "logic":
        # AGGRESSIVE: force specific output format, forbid rambling
        return (f"Solve this logic puzzle. Work through the constraints, "
                f"then output your FINAL answer in this EXACT format on the last line:\n"
                f"Final order: 1st: X, 2nd: Y, 3rd: Z, 4th: W\n\n"
                f"{prompt}")
    instructions = {
        "factual": "Answer concisely in 2-3 sentences.\n\n",
        "math": "Show brief steps, then state the final answer clearly.\n\n",
        "sentiment": "Classify the sentiment with brief justification.\n\n",
        "code_debugging": "Identify the bug, then provide corrected code.\n\n",
        "code_generation": "Write clean, correct code with brief explanation.\n\n",
    }
    return f"{instructions.get(category, '')}{prompt}"


def load_tasks(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_results(path: str, results: list) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def process_task(client: FireworksClient, task: dict, local_ready: bool) -> dict:
    task_id = task["task_id"]
    prompt = task["prompt"]

    category = classify_task(prompt)
    
    # Use category-specific prompt only for Fireworks calls
    fireworks_prompt = build_prompt(category, prompt)
    # For local model, use cleaner prompt without extra instructions
    local_prompt = f"Task: {prompt}\nAnswer:"

    # STEP 1: Try zero-token local path for eligible categories
    if should_try_local(category):
        local_ans = None
        
        # First: try real local GGUF model
        if local_ready:
            local_max_tokens = 90 if category == "sentiment" else min(get_max_tokens(category), 300)
            local_ans = local_infer(local_prompt, max_tokens=local_max_tokens)
            # Clean up local model output
            if local_ans:
                local_ans = local_ans.strip()
                # Remove any trailing thinking markers
                for marker in ["</s>", "<|im_end|>", "<|end|>", "[/INST]"]:
                    local_ans = local_ans.replace(marker, "").strip()

        # Second: fall back to pure heuristics if local model unavailable or failed
        if not local_ans or len(local_ans) < 3:
            local_ans = local_answer_heuristic(category, prompt)

        if local_ans and len(local_ans) >= 3:
            check = basic_sanity_check(prompt, category, local_ans)
            if check["passed"]:
                model_label = "LOCAL_QWEN2.5-3B" if (local_ready and len(local_ans) > 10) else "LOCAL_HEURISTIC"
                print(f"[OK] {task_id}: {category} -> {model_label} (0 tokens)")
                return {
                    "task_id": task_id, "answer": local_ans,
                    "_category": category, "_model_used": model_label,
                    "_escalated": False, "_tokens": 0
                }
            print(f"[WARN] {task_id}: Local answer failed sanity: {check['issues']}")

    # STEP 2: Fireworks, walking a fallback chain of models.
    # Never trust a single model to be deployed — try the best-fit model for
    # this category first, then fall through the rest of ALLOWED_MODELS if it
    # 404s or errors, so one undeployed model can't zero out a category.
    chain = build_model_chain(category, client.allowed_models, client.available_models)
    max_tokens = get_max_tokens(category)

    if not chain:
        return {
            "task_id": task_id, "answer": "",
            "_category": category, "_model_used": None,
            "_escalated": False, "_tokens": 0
        }

    tokens_spent = 0
    answer = ""
    model_used = None
    escalated = False
    last_exc = None

    for i, candidate in enumerate(chain):
        try:
            answer = client.call(candidate, fireworks_prompt, max_tokens=max_tokens)
        except Exception as e:
            print(f"[SKIP] {task_id}: {candidate} failed ({e}), trying next in chain")
            last_exc = e
            continue

        tokens_spent += client.last_call_tokens
        model_used = candidate
        escalated = i > 0

        check = basic_sanity_check(prompt, category, answer)
        if check["passed"]:
            break
        print(f"[WARN] {task_id}: {candidate} answer failed sanity: {check['issues']}, trying next")
        # keep the best-so-far answer in case every remaining candidate also fails
    else:
        pass

    if model_used is None:
        print(f"[ERROR] {task_id}: every model in chain failed. Last error: {last_exc}")

    print(f"[FW] {task_id}: {category} -> {model_used} ({tokens_spent} tokens, chain len {len(chain)})")
    return {
        "task_id": task_id, "answer": answer,
        "_category": category, "_model_used": model_used,
        "_escalated": escalated, "_tokens": tokens_spent
    }


def main():
    start_time = time.time()

    try:
        tasks = load_tasks(INPUT_PATH)
    except Exception as e:
        print(f"[FATAL] Could not read {INPUT_PATH}: {e}", file=sys.stderr)
        sys.exit(1)

    base_url = os.environ.get("FIREWORKS_BASE_URL")
    api_key = os.environ.get("FIREWORKS_API_KEY")
    allowed_models_raw = os.environ.get("ALLOWED_MODELS", "")
    allowed_models = [m.strip() for m in allowed_models_raw.split(",") if m.strip()]

    if not base_url or not api_key or not allowed_models:
        print("[FATAL] Missing required environment variables.", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Allowed models: {allowed_models}")
    client = FireworksClient(base_url=base_url, api_key=api_key, allowed_models=allowed_models)

    local_ready = is_local_model_available()
    print(f"[INFO] Local model available: {local_ready}")

    results = []
    for task in tasks:
        elapsed = time.time() - start_time
        if elapsed > MAX_RUNTIME_SECONDS:
            print(f"[WARN] Runtime limit approaching, stopping at {len(results)}/{len(tasks)}", file=sys.stderr)
            break
        try:
            result = process_task(client, task, local_ready)
        except Exception as e:
            print(f"[ERROR] Task {task.get('task_id')} failed: {e}", file=sys.stderr)
            result = {"task_id": task.get("task_id"), "answer": "",
                      "_category": None, "_model_used": None, "_escalated": False, "_tokens": 0}
        results.append(result)

    # Write clean results (only task_id and answer, per spec)
    clean_results = [{"task_id": r["task_id"], "answer": r["answer"]} for r in results]
    write_results(OUTPUT_PATH, clean_results)

    # Write dashboard for our visibility
    local_count = sum(1 for r in results if r.get("_model_used") in ("LOCAL_QWEN2.5-3B", "LOCAL_HEURISTIC"))
    fw_count = sum(1 for r in results if r.get("_model_used") and "LOCAL" not in str(r.get("_model_used", "")))
    
    dashboard = {
        "total_fireworks_tokens": client.total_tokens_used,
        "total_tasks": len(results),
        "local_answers": local_count,
        "fireworks_answers": fw_count,
        "escalations": sum(1 for r in results if r.get("_escalated")),
        "tasks": [
            {"task_id": r["task_id"], "category": r.get("_category"),
             "model": r.get("_model_used"), "tokens": r.get("_tokens")}
            for r in results
        ]
    }
    dashboard_path = "/output/token_dashboard.json"
    try:
        with open(dashboard_path, "w") as f:
            json.dump(dashboard, f, indent=2)
    except Exception:
        pass

    print(f"\n[DONE] {len(results)} tasks | FW tokens: {client.total_tokens_used} | Local: {local_count}")
    sys.exit(0)


if __name__ == "__main__":
    main()