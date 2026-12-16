"""Language model backends for Part D.

Both backends provide the same interface, `generate(prompt) -> str`:

* `LocalLLM` runs Qwen 2.5 0.5B Instruct on the CPU with `transformers` and
  deterministic greedy decoding. This is the free option recommended by the
  assignment. The model is open source, requires no account or API key, and works
  offline after one download.
* `StubLLM` is the deterministic keyword stub in `src/support_llm.py`. It is used
  on computers that cannot run the model.

The output always states which backend was used, because the results of a
rule-based stub and a language model must not be presented as equivalent.

Decoding is greedy (`do_sample=False`). The parameter `temperature=0` is not
used, because `transformers` raises an error when it is combined with sampling
and it has no effect without sampling.
"""

import torch

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 24


class LocalLLM:
    """Qwen 2.5 0.5B Instruct on CPU, greedy decoding."""

    kind = "local instruction model"

    def __init__(self, model_name=MODEL_NAME, dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # bfloat16 needs half the memory of float32. Computers without hardware
        # support for bfloat16 calculate faster with float32.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, low_cpu_mem_usage=True
        )
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def describe(self):
        return (f"{self.model_name} ({self.param_count / 1e6:.1f}M parameters, "
                f"CPU, {str(self.model.dtype).removeprefix('torch.')}, greedy decoding)")

    def _encode(self, prompt):
        # transformers 5.x returns a BatchEncoding from apply_chat_template, so
        # return_dict=True is used and the result is passed to the model.
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

    def first_token_difference(self, prompt, a, b):
        """Return logit(a) - logit(b) for the first token of the answer."""
        token = lambda word: self.tokenizer.encode(word, add_special_tokens=False)[0]
        with torch.no_grad():
            logits = self.model(**self._encode(prompt)).logits[0, -1].float()
        return float(logits[token(a)] - logits[token(b)])

    def generate(self, prompt):
        inputs = self._encode(prompt)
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
    """Return (backend, description). Uses the stub and states the reason if loading fails."""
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
