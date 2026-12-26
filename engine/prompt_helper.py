"""A small language model that turns a short prompt into a richer one."""

import re

from .models import PROMPT_HELPER

MAX_TOKENS = 170  # about 120 words, which leaves room for styles in what Schnell can read

# ZeroGPU time for one prompt, including moving the model to the GPU. A guess until measured.
SECONDS = 15


class PromptHelper:
    """Kept in normal memory and moved to the GPU only to write, so images have the GPU to themselves."""

    def __init__(self):
        self.model = self.tokenizer = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        repo, revision = PROMPT_HELPER["repo"], PROMPT_HELPER["revision"]
        print("Loading the prompt helper. The first time, this is a large download.", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16).eval()

    def write(self, prompt, seed, device="cuda"):
        import torch

        messages = [{"role": "system", "content": PROMPT_HELPER["instructions"]}, {"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True,
        )
        try:
            self.model.to(device)
            with torch.inference_mode():
                torch.manual_seed(seed)
                output = self.model.generate(
                    **inputs.to(device), max_new_tokens=MAX_TOKENS, do_sample=True, temperature=0.7, top_p=0.9, top_k=40,
                )
        finally:
            self.model.to("cpu")
            if device == "cuda":
                torch.cuda.empty_cache()
        return tidy(self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


def tidy(text):
    """The prompt alone: one line, no label or wrapping quotes, and no half-finished last sentence."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = " ".join(text.replace("**", "").split())
    text = re.sub(r"^(?:(?:enhanced|image|rewritten|final) )?prompt:\s*", "", text, flags=re.I)
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”" and not re.search("[\"“”]", text[1:-1]):
        text = text[1:-1].strip()
    if text and text[-1] not in ".!?\"”":
        end = max(text.rfind(mark) for mark in (". ", "! ", "? "))
        text = text[: end + 1] if end > 0 else text
    return text


def drop_unwanted(enhanced, prompt):
    """Remove sentences that put words in the picture which the visitor didn't ask for, or list what isn't there.

    FLUX doesn't understand "no", so naming something absent can make it appear.
    """
    sentences = re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"”])\s+", enhanced)
    asked = [
        sentence for sentence in sentences
        if not re.match(r"(no|there (is|are) no)\b", sentence, flags=re.I)
        and all(words.strip(" .,!?").lower() in prompt.lower() for words in re.findall(r"[\"“]([^\"“”]+)[\"”]", sentence))
    ]
    return " ".join(asked)


def keep_words(enhanced, prompt, words):
    """Put back any LoRA trigger words that were in the prompt but got lost."""
    for word in reversed(words):
        if word and word.lower() in prompt.lower() and word.lower() not in enhanced.lower():
            enhanced = f"{word}, {enhanced}" if enhanced else word
    return enhanced
