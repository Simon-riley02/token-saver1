"""
category_router.py
Classifies tasks into 8 categories using keyword heuristics.
Picks cheap/strong Fireworks model pairs.
Decides which categories should attempt local model first.
"""

import re

CATEGORIES = [
    "factual", "math", "sentiment", "summarization",
    "ner", "code_debugging", "logic", "code_generation",
]


def classify_task(prompt: str) -> str:
    lowered = prompt.lower()
    p = prompt

    # CODE DETECTION
    code_signals = ("def " in p or "```" in p or "function" in lowered or
                    "class " in p or "import " in p or "return " in p or
                    "error" in lowered or "exception" in lowered or
                    "buggy" in lowered or "supposed to" in lowered or
                    "print(" in p or "= " in p and "for " in p)
    
    debug_signals = any(kw in lowered for kw in [
        "bug", "fix the", "error in", "debug", "correct the code",
        "what's wrong", "broken", "does not work", "isn't working",
        "fails to", "throws an error", "traceback", "buggy", "wrong output",
        "has a bug", "should return", "incorrect output", "fix this"
    ])
    if code_signals and debug_signals:
        return "code_debugging"

    if any(kw in lowered for kw in [
        "write a function", "write a python", "implement a", "write code",
        "write a program", "create a function", "build a script",
        "code that", "function that", "program that", "script that",
        "write a function that", "returns the second-largest",
        "write a python function", "implement", "create a function"
    ]):
        return "code_generation"

    # NER
    if any(kw in lowered for kw in [
        "extract", "named entit", "identify all", "list the people",
        "list the organizations", "list the locations", "list entities",
        "entities in", "extract entities", "named entities", "identify all named",
        "find all", "person", "organization", "location" 
    ]) and ("entity" in lowered or "entit" in lowered or "extract" in lowered or "identify" in lowered):
        return "ner"

    # SENTIMENT
    if any(kw in lowered for kw in [
        "sentiment", "positive or negative", "how does the writer feel",
        "classify the tone", "is this review", "tone of",
        "attitude", "mood", "sarcastic", "sarcasm", "feeling",
        "emotion", "opinion", "stance", "what is the sentiment"
    ]):
        return "sentiment"

    # SUMMARIZATION
    if any(kw in lowered for kw in [
        "summarize", "summarise", "condense", "one sentence summary",
        "tl;dr", "brief summary", "in one sentence", "in a sentence",
        "short summary", "main points", "key takeaways", "exactly one sentence",
        "one-sentence summary"
    ]):
        return "summarization"

    # LOGIC
    if any(kw in lowered for kw in [
        "logic puzzle", "deductive", "logical reasoning", "solve the puzzle",
        "who owns", "who is", "determine the exact", "in what order",
        "which of the following", "which one", "which person", "each own",
        "who finished", "who came in", "who was"
    ]):
        return "logic"

    constraint_words = ["does not", "did not", "not own", "not finish", "before", "after",
                        "immediately", "exactly", "different", "each", "only", "neither",
                        "no ties", "not last", "not first", "but not", "however"]
    has_constraints = any(kw in lowered for kw in constraint_words)
    name_pattern = r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|\b[A-Z]\b)"
    names_found = re.findall(name_pattern, p)
    filtered_names = [n for n in names_found if n not in ("I", "A", "The", "This", "In", "To")]
    if has_constraints and len(filtered_names) >= 3:
        return "logic"
    if any(kw in lowered for kw in ["runners", "race", "finished", "order", "no ties", "ranking"]):
        return "logic"

    # MATH
    math_keywords = [
        "percent", "%", "how many", "calculate", "what is the total",
        "sum of", "average", "ratio", "km/h", "profit", "interest rate",
        "how long", "how much", "solve", "equation", "rate",
        "per minute", "per hour", "per day", "tank", "fill", "drains",
        "speed", "distance", "area", "volume", "cost", "price",
        "discount", "tax", "tip", "divided by", "multiplied by",
        "square root", "factorial", "original price", "liters per",
        "how long will it take", "items remain", "sells", "bought",
        "total cost", "each", "remaining", "left"
    ]
    has_numbers = re.search(r"\d", prompt) is not None
    if any(kw in lowered for kw in math_keywords) and has_numbers:
        return "math"
    if any(kw in lowered for kw in ["solve for x", "find x", "quadratic", "derivative", "integral"]):
        return "math"

    return "factual"


def find_model_by_pattern(patterns: list, allowed_models: list) -> str:
    for pattern in patterns:
        for model in allowed_models:
            if pattern in model.lower():
                return model
    return None


def pick_models_for_category(category: str, allowed_models: list, available_models: list = None) -> tuple:
    usable = [m for m in allowed_models if m in available_models] if available_models else allowed_models

    def find(patterns):
        return find_model_by_pattern(patterns, usable)

    gemma_strong = (find(["gemma-4-31b-it-nvfp4", "31b-it-nvfp4"]) or
                    find(["gemma-4-31b-it", "31b-it"]))
    kimi_code = find(["kimi-k2p7-code", "kimi-k2p7"])
    minimax = find(["minimax-m3", "minimax"])
    # NOTE: "e4b" added because Steve's announcement specifically named
    # Gemma 4 E4B as the cheapest recommended deploy — our old pattern list
    # ("26b-a4b-it") would never match it even if it were the only Gemma
    # variant actually deployed.
    gemma_cheap = (find(["gemma-4-26b-a4b-it", "26b-a4b-it"]) or
                   find(["gemma-4-e4b", "e4b"]))

    fallback = usable[0] if usable else (allowed_models[0] if allowed_models else None)

    # For code tasks, prefer kimi (code-specialized), then minimax, then gemma
    # For logic, prefer minimax or strong gemma
    # For others (fallback from local), use cheap gemma
    category_map = {
        "code_debugging": (kimi_code or minimax or gemma_cheap or fallback, 
                          gemma_strong or minimax or fallback),
        "code_generation": (kimi_code or minimax or gemma_cheap or fallback, 
                           gemma_strong or minimax or fallback),
        "math": (gemma_cheap or minimax or fallback, gemma_strong or minimax or fallback),
        "logic": (minimax or gemma_cheap or fallback, gemma_strong or minimax or fallback),
        "factual": (gemma_cheap or minimax or fallback, gemma_strong or minimax or fallback),
        "summarization": (gemma_cheap or minimax or fallback, gemma_strong or minimax or fallback),
        "sentiment": (gemma_cheap or minimax or fallback, gemma_strong or minimax or fallback),
        "ner": (gemma_cheap or minimax or fallback, gemma_strong or minimax or fallback),
    }

    cheap, strong = category_map.get(category, (fallback, fallback))
    if cheap == strong:
        strong = None
    return cheap, strong


def build_model_chain(category: str, allowed_models: list, available_models: list = None) -> list:
    """
    Ordered list of models to try for this category. cheap/strong go first
    (they're the best fit for the category), then every other
    allowed+available model as a last-resort fallback so a single undeployed
    model never zeroes out a whole category.
    """
    cheap, strong = pick_models_for_category(category, allowed_models, available_models)
    usable = [m for m in allowed_models if m in available_models] if available_models else allowed_models

    chain = []
    for m in (cheap, strong):
        if m and m not in chain:
            chain.append(m)
    for m in usable:
        if m not in chain:
            chain.append(m)
    return chain


# Categories where local model is tried FIRST.
# Matches the intended architecture (see agent.py docstring / README): the
# real Qwen2.5-3B GGUF model + heuristic fallback exist for all of these.
# Previously only "summarization" was listed here — factual/math/sentiment/ner
# were silently skipping the zero-token path and going straight to Fireworks.
LOCAL_FIRST_CATEGORIES = {
    "sentiment"
}


def should_try_local(category: str) -> bool:
    return category in LOCAL_FIRST_CATEGORIES


def get_max_tokens(category: str) -> int:
    return {
        "sentiment": 90,         # was 70 — still truncating
        "summarization": 150,    # now Fireworks-routed
        "ner": 400,
        "factual": 200,
        "math": 450,             # was 250 — deepseek needs more for multi-step
        "logic": 1000,
        "code_debugging": 650,
        "code_generation": 700,
    }.get(category, 250)