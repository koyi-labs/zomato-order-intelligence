"""Language-model backends for Part D.

Two backends with the same `generate(prompt) -> str` interface:

* `LocalLLM` - Qwen 2.5 0.5B Instruct run locally on CPU through
  `transformers`, with deterministic greedy decoding. This is the brief's
  preferred free path: it is open source, needs no account or API key, and works
  offline after a one-time download.
* `StubLLM` - the deterministic keyword/overlap stub in `src/support_llm.py`,
  kept as the documented fallback for machines that cannot run the model.

Which one ran is always reported, because a rule-based stub and a real language
model are different evidence and must never be presented as the same thing.

Decoding is greedy (`do_sample=False`). `temperature=0` is not passed: in
`transformers` it raises when combined with sampling, and with sampling off it
has no meaning.
"""

import torch

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 24


class LocalLLM:
    """Qwen 2.5 0.5B Instruct on CPU, greedy decoding."""

    kind = "local instruction model"

    def __init__(self, model_name=MODEL_NAME):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # bfloat16 halves the memory footprint against float32 and this model is
        # small enough that CPU bfloat16 inference is fast enough for 200 calls.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def describe(self):
        return (f"{self.model_name} ({self.param_count / 1e6:.1f}M parameters, "
                f"CPU, bfloat16, greedy decoding)")

    def generate(self, prompt):
        # transformers 5.x returns a BatchEncoding from apply_chat_template, so
        # return_dict=True is requested and the result is splatted into generate.
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,                       # deterministic, greedy
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def load_backend(prefer_local=True):
    """Return (backend, description). Falls back to the stub with a reason."""
    if prefer_local:
        try:
            backend = LocalLLM()
            return backend, backend.describe()
        except Exception as exc:                       # noqa: BLE001
            reason = f"{type(exc).__name__}: {str(exc)[:160]}"
            from src.support_llm import StubLLM
            return StubLLM(), (
                f"deterministic stub (NOT a language model); the local model "
                f"could not be loaded: {reason}"
            )
    from src.support_llm import StubLLM
    return StubLLM(), "deterministic stub (NOT a language model), selected explicitly"
