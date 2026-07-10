"""
fireworks_client.py
Thin wrapper around Fireworks-compatible API.
Skips model probing in production to save tokens.
"""

import os
import time
import json
import requests


class FireworksClient:
    def __init__(self, base_url: str, api_key: str, allowed_models: list):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.allowed_models = allowed_models
        self.total_tokens_used = 0
        self.last_call_tokens = 0
        self.call_count = 0
        self.available_models = []

        # Probe by default. "Allowed" != "deployed" — a model can be on the
        # allow-list and still 404 until someone deploys it on the Fireworks
        # dashboard. Probing costs ~10 tokens/model but is a raw request, not
        # routed through call(), so it does NOT touch total_tokens_used.
        skip_probe = os.environ.get("SKIP_MODEL_PROBE", "0") == "1"
        
        if skip_probe:
            print(f"[INFO] Skipping model probe (SKIP_MODEL_PROBE=1)")
            print(f"[INFO] Assuming all {len(allowed_models)} models are available")
            self.available_models = list(allowed_models)
        else:
            print(f"[INFO] Probing {len(allowed_models)} models...")
            self._probe_models()

    def _probe_models(self):
        """Probe each model to see which are accessible. Costs ~10 tokens per model."""
        for model in self.allowed_models:
            try:
                url = f"{self.base_url}/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 3,
                    "temperature": 0
                }
                response = requests.post(url, headers=headers, json=payload, timeout=15)
                if response.status_code == 200:
                    self.available_models.append(model)
                    print(f"[OK] Model available: {model}")
                else:
                    print(f"[SKIP] Model not available ({response.status_code}): {model}")
            except Exception as e:
                print(f"[SKIP] Model probe failed for {model}: {e}")

        if not self.available_models:
            print("[WARN] No models accessible! Using full allowed list as fallback.")
            self.available_models = list(self.allowed_models)

    def call(self, model: str, prompt: str, max_tokens: int = 250) -> str:
        """Call chat completions with retry."""
        if model not in self.allowed_models:
            raise ValueError(f"Model '{model}' not in ALLOWED_MODELS")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2
        }

        last_err = Exception("Unknown error")
        for attempt in range(3):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=120)
                
                if response.status_code == 429:
                    wait = 2 * (attempt + 1)
                    print(f"[WARN] Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue

                if response.status_code == 404:
                    # Model not deployed. Retrying the SAME model wastes runtime
                    # (we have a 9-minute budget across 19 tasks) — fail fast so
                    # the caller can move to the next model in its chain.
                    raise requests.HTTPError(
                        f"HTTP 404 (model not deployed on Fireworks): {model}",
                        response=response
                    )

                if response.status_code in (502, 503) and attempt < 2:
                    time.sleep(1.0)
                    continue
                    
                if response.status_code != 200:
                    err_msg = f"HTTP {response.status_code}: {response.text[:300]}"
                    last_err = requests.HTTPError(err_msg, response=response)
                    if attempt < 2:
                        time.sleep(0.5)
                        continue
                    raise last_err
                
                data = response.json()
                usage = data.get("usage", {})
                call_tokens = usage.get("total_tokens", 0)
                self.total_tokens_used += call_tokens
                self.last_call_tokens = call_tokens
                self.call_count += 1

                # Extract response text
                choice = data.get("choices", [{}])[0]
                msg = choice.get("message", {})
                
                if msg.get("content"):
                    return msg["content"]
                if msg.get("reasoning_content"):
                    return msg["reasoning_content"]
                if choice.get("text"):
                    return choice["text"]
                delta = choice.get("delta", {})
                if delta.get("content"):
                    return delta["content"]
                if delta.get("reasoning_content"):
                    return delta["reasoning_content"]
                    
                print(f"[WARN] Unexpected response: {json.dumps(data)[:300]}")
                return str(choice)
                
            except requests.exceptions.RequestException as e:
                last_err = e
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(0.3)

        print(f"[ERROR] Fireworks call failed after 3 attempts: {last_err}")
        raise last_err