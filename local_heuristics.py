import os
import re

LLAMA_AVAILABLE = False
try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
except ImportError:
    pass

_LOCAL_MODEL = None


def _load_model():
    global _LOCAL_MODEL
    if _LOCAL_MODEL is not None:
        return _LOCAL_MODEL
    if not LLAMA_AVAILABLE:
        print("[INFO] llama-cpp-python not installed, heuristics only")
        return None

    model_paths = [
        "/models/qwen2.5-3b-instruct-q4_k_m.gguf",
        "/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "/app/models/qwen2.5-3b-instruct-q4_k_m.gguf",
        "/models/qwen2.5-3b-instruct-q4_k_s.gguf",
    ]
    model_path = next((p for p in model_paths if os.path.exists(p)), None)

    if not model_path:
        for search_dir in ["/models", "/app/models", "."]:
            if os.path.isdir(search_dir):
                ggufs = [f for f in os.listdir(search_dir) if f.endswith(".gguf")]
                if ggufs:
                    qwen = [f for f in ggufs if "qwen" in f.lower()]
                    chosen = qwen[0] if qwen else ggufs[0]
                    model_path = os.path.join(search_dir, chosen)
                    break

    if not model_path:
        print("[INFO] No GGUF model found, using heuristics only")
        return None

    try:
        n_threads = min(2, os.cpu_count() or 2)
        _LOCAL_MODEL = Llama(model_path=model_path, n_ctx=1024, n_threads=n_threads, n_batch=256, verbose=False, logits_all=False)
        print(f"[INFO] Loaded local model: {os.path.basename(model_path)}")
        return _LOCAL_MODEL
    except Exception as e:
        print(f"[WARN] Failed to load model: {e}")
        return None


def local_infer(prompt: str, max_tokens: int = 150) -> str:
    model = _load_model()
    if model is None:
        return ""
    try:
        output = model(prompt, max_tokens=max_tokens, temperature=0.2, top_p=0.9,
                       stop=["</s>", "<|im_end|>", "<|end|>", "\n\n","\n", "User:", "Human:", "Question:"],
                       echo=False)
        return output["choices"][0]["text"].strip()
    except Exception as e:
        print(f"[WARN] Local inference error: {e}")
        return ""


def is_local_model_available() -> bool:
    return _load_model() is not None


def _sentiment_heuristic(prompt: str) -> str:
    """FIXED: Better extraction + sarcasm detection that actually works."""
    text = prompt
    
    # FIXED: Added "tone of" and more variants to extraction list
    for kw in ["sentiment of", "sentiment:", "classify the sentiment",
               "what is the sentiment", "sentiment in", "analyze the sentiment",
               "tone of", "what's the tone", "what is the tone", "classify the tone",
               "the tone of", "the sentiment of"]:
        idx = prompt.lower().find(kw)
        if idx >= 0:
            text = prompt[idx + len(kw):].strip()
            # Strip leading punctuation/words
            for strip_word in [":", " this", " the", " that"]:
                if text.lower().startswith(strip_word):
                    text = text[len(strip_word):].strip()
            break

    text_lower = text.lower()
    
    positive_words = ["great", "excellent", "amazing", "love", "good", "best",
                      "wonderful", "fantastic", "happy", "pleased", "awesome",
                      "delicious", "enjoyed", "perfect", "outstanding", "brilliant",
                      "highly recommend", "impressed", "satisfied", "beautiful",
                      "comfortable", "friendly", "clean", "fresh", "recommend",
                      "favorite", "incredible", "superb"]
    
    negative_words = ["bad", "terrible", "awful", "hate", "worst", "horrible",
                      "disappointed", "slow", "cold", "painful", "annoying",
                      "ugh", "sucks", "waste", "poor", "rude", "dirty",
                      "overpriced", "bland", "dry", "tasteless", "inedible",
                      "never again", "avoid", "stay away", "unfortunately",
                      "disgusting", "mediocre", "unprofessional", "negligent",
                      "boring", "frustrated", "frustrating", "worse"]

    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)

    # FIXED: Sarcasm detection — no longer requires neg_count > 0
    # "oh great" + "another" + "could've been" are all sarcasm signals
    sarcasm_phrases = [
        "oh great", "oh wonderful", "just what i needed", "oh fantastic",
        "oh boy", "how nice", "thanks a lot", "oh lovely"
    ]
    sarcasm_context_words = [
        "another", "could've been", "could have been", "yet another",
        "just what", "as expected", "of course"
    ]
    
    has_sarcasm_phrase = any(s in text_lower for s in sarcasm_phrases)
    has_sarcasm_context = any(s in text_lower for s in sarcasm_context_words)
    
    # Check for ALL CAPS emphasis (e.g., "ANOTHER") — common in sarcastic text
    has_caps_emphasis = bool(re.search(r'\b[A-Z]{3,}\b', text))
    
    if has_sarcasm_phrase and (has_sarcasm_context or has_caps_emphasis or neg_count > 0):
        return "Negative with sarcasm. Despite using positive-sounding phrases like 'oh great,' the context (repetition, emphasis, or dissatisfaction markers) makes it clear the writer is expressing frustration or annoyance."
    
    # "could've been" alone is a strong sarcastic/negative signal
    if "could've been" in text_lower or "could have been" in text_lower:
        return "Negative with sarcasm. The phrase 'could've been' implies the reality was worse than the hypothetical alternative."
    
    # ALL CAPS word in otherwise normal text often signals frustration
    if has_caps_emphasis and neg_count == 0 and pos_count == 0:
        return "Negative. The use of all-caps emphasis suggests frustration or strong emotion."

    if neg_count > pos_count + 1:
        return "Negative. The text expresses dissatisfaction or criticism."
    elif pos_count > neg_count + 1:
        return "Positive. The text expresses satisfaction or praise."
    elif neg_count > 0 and pos_count == 0:
        return "Negative. The text expresses dissatisfaction."
    elif pos_count > 0 and neg_count == 0:
        return "Positive. The text expresses satisfaction."
    elif neg_count > pos_count:
        return "Negative. The text leans toward dissatisfaction."
    elif pos_count > neg_count:
        return "Positive. The text leans toward satisfaction."
    
    return "Neutral. The text does not express strong positive or negative sentiment."


def _summarize_heuristic(prompt: str) -> str:
    """FIXED: Detects when input is already one sentence (can't extractively summarize)."""
    text = prompt
    prefixes = ["summarize:", "summarize this:", "summarize the following:",
                "summarize this in exactly one sentence:", "summarize concisely:",
                "brief summary:", "short summary:", "tl;dr:", "tl;dr",
                "in one sentence:", "in a sentence:", "provide a one-sentence summary",
                "write a one-sentence summary", "summarize in one sentence",
                "one-sentence summary"]
    
    for prefix in prefixes:
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip().lstrip(":").lstrip()
            break
    else:
        for kw in ["summarize", "summarise", "tl;dr"]:
            idx = text.lower().find(kw)
            if idx >= 0:
                after = text[idx + len(kw):].strip()
                for strip_word in [":", " this", " the following", " in one sentence"]:
                    if after.lower().startswith(strip_word):
                        after = after[len(strip_word):].strip()
                if len(after) > 50:
                    text = after
                    break

    # FIXED: If the text to summarize is only 1-2 sentences, 
    # extractive summarization CAN'T work — return empty to fall through to Fireworks
    sentences = re.split(r'(?<=[.!?])\s+', text)
    real_sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    
    if len(real_sentences) <= 2:
        # Can't meaningfully summarize 1-2 sentences extractively
        return ""
    
    instruction_words = ["summarize", "summarise", "provide", "write", "give",
                        "create", "generate", "please", "task"]
    
    candidates = []
    for s in real_sentences:
        if not any(s.lower().startswith(w) for w in instruction_words) and not s.endswith("?"):
            candidates.append(s)
    
    if candidates:
        summary = candidates[0]
        # FIXED: If "summary" is >70% the length of original, it's a copy, not a summary
        original_len = len(text)
        if len(summary) > original_len * 0.7:
            return ""  # Fall through to Fireworks
        return summary
    
    return ""


def _math_heuristic(prompt: str) -> str:
    match = re.search(r'(\d+(?:\.\d+)?)\s*%?\s*percent\s*(?:of)?\s*(\d+(?:\.\d+)?)', prompt.lower())
    if match:
        try:
            pct = float(match.group(1))
            base = float(match.group(2))
            return str(pct * base / 100)
        except:
            pass
    return ""


def local_answer_heuristic(category: str, prompt: str) -> str:
    """Try heuristics. Returns empty string if heuristic can't handle it (falls to Fireworks)."""
    if category == "sentiment":
        return _sentiment_heuristic(prompt)
    elif category == "summarization":
        return _summarize_heuristic(prompt)
    elif category == "math":
        return _math_heuristic(prompt)
    # factual and NER: heuristics too unreliable, return empty
    return ""