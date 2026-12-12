"""Optional, untouched HF causal-model policy. Imports only inside torch environment."""

from __future__ import annotations

import importlib
import time
from collections.abc import Sequence
from typing import Any

from .policies import Generation, GenerationLimits, Message, TokenLimit


class HFPolicy:
    def __init__(self, snapshot: str, seed: int = 0) -> None:
        # Dynamic imports keep CPU verification independent of GPU packages.
        self.torch: Any = importlib.import_module("torch")
        hf: Any = importlib.import_module("transformers")
        if not self.torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; CPU fallback is not allowed for this baseline")
        self.torch.manual_seed(seed)
        self.torch.set_num_threads(4)
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.torch.backends.cudnn.allow_tf32 = False
        self.tokenizer: Any = hf.AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        self.model: Any = hf.AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=self.torch.float16,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        self.model.to("cuda")
        self.model.eval()
        self.model.requires_grad_(False)
        torch = self.torch

        class FiniteScores:
            def __call__(self, input_ids: Any, scores: Any) -> Any:
                if not torch.isfinite(scores).all().item():
                    raise RuntimeError("Nonfinite model logits; stop the run")
                return scores

        self.logits_processors: Any = hf.LogitsProcessorList([FiniteScores()])
        self.decode_config: Any = hf.GenerationConfig(
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

    def generate(self, messages: Sequence[Message], limits: GenerationLimits) -> Generation:
        prompt = self.tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        prompt_ids = tuple(encoded["input_ids"][0].tolist())
        if len(prompt_ids) > limits.prompt_tokens or len(prompt_ids) >= limits.total_tokens:
            raise TokenLimit("prompt_or_total_tokens")
        new_tokens = min(limits.new_tokens, limits.total_tokens - len(prompt_ids))
        inputs = {k: v.to("cuda") for k, v in encoded.items()}
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                generation_config=self.decode_config,
                max_new_tokens=new_tokens,
                logits_processor=self.logits_processors,
                return_dict_in_generate=True,
                output_scores=False,
            )
        self.torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        completion = tuple(output.sequences[0, len(prompt_ids) :].tolist())
        # Only the terminal EOS is protocol framing. Preserve other generated
        # control tokens so strict parsing cannot turn malformed raw output into
        # an accepted move. EOS remains in completion_ids and token accounting.
        visible = completion
        if visible and visible[-1] == self.tokenizer.eos_token_id:
            visible = visible[:-1]
        text = self.tokenizer.decode(
            visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return Generation(text, prompt, prompt_ids, completion, seconds)
