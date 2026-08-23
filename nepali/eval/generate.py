"""Generate continuations from held-out prefixes for Model L (Nepali).

The assignment asks for continuations of held-out prefixes under greedy
decoding and temperatures 0.5, 1.0 and 1.5, scored against the true
continuation from the held-out set. This module builds those (prefix,
reference) pairs from real held-out documents and runs the decoding.

Prefix/reference construction: each held-out document is tokenized, the
first `prefix_tokens` ids become the prompt, and the next
`continuation_tokens` ids become the reference continuation. Documents too
short to supply both are skipped rather than padded, so every evaluated
pair is real text -- padding would put tokens in the reference that the
model was never given a fair chance to predict.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_collection.common.sources import read_documents  # noqa: E402
from nepali.model.transformer import TransformerLM  # noqa: E402


@dataclass
class PromptPair:
    """One held-out prefix and the true continuation that followed it."""

    prefix_ids: list[int]
    reference_ids: list[int]
    prefix_text: str
    reference_text: str


def build_prompt_pairs(
    shard_dir: Path,
    tokenizer,
    n_samples: int,
    prefix_tokens: int = 64,
    continuation_tokens: int = 64,
) -> list[PromptPair]:
    """Build (prefix, reference-continuation) pairs from held-out documents.

    Args:
        shard_dir: Held-out split's shard directory (val or test).
        tokenizer: SentencePieceProcessor for this language.
        n_samples: How many pairs to build.
        prefix_tokens: Prompt length in tokens.
        continuation_tokens: Reference continuation length in tokens.

    Returns:
        Up to `n_samples` pairs; fewer if the split runs out of documents
        long enough to supply both a prefix and a full continuation.
    """
    needed = prefix_tokens + continuation_tokens
    pairs: list[PromptPair] = []

    for doc in read_documents(shard_dir):
        ids = tokenizer.encode(doc.text)
        if len(ids) < needed:
            continue
        prefix_ids = ids[:prefix_tokens]
        reference_ids = ids[prefix_tokens:needed]
        pairs.append(
            PromptPair(
                prefix_ids=prefix_ids,
                reference_ids=reference_ids,
                prefix_text=tokenizer.decode(prefix_ids),
                reference_text=tokenizer.decode(reference_ids),
            )
        )
        if len(pairs) >= n_samples:
            break

    return pairs


@torch.no_grad()
def generate_continuations(
    model: TransformerLM,
    pairs: list[PromptPair],
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    greedy: bool = False,
    temperature: float = 1.0,
    batch_size: int = 8,
) -> list[str]:
    """Decode a continuation for each prompt pair under one decoding setting.

    Prompts are batched (all prefixes here are the same length by
    construction, so no padding or attention-mask handling is needed) and
    only the newly generated tokens are decoded -- the prompt is stripped
    from the output so metrics compare continuation against continuation,
    not prompt+continuation against continuation, which would inflate every
    overlap score by the shared prefix.

    Args:
        model: Trained language model.
        pairs: Prompt pairs from :func:`build_prompt_pairs`.
        tokenizer: SentencePieceProcessor, for decoding generated ids.
        device: Device to run on.
        max_new_tokens: How many tokens to generate per prompt.
        greedy: If True, argmax decoding; `temperature` is then ignored.
        temperature: Sampling temperature when `greedy` is False.
        batch_size: Prompts decoded per forward pass.

    Returns:
        One decoded continuation string per input pair, in the same order.
    """
    model.eval()
    outputs: list[str] = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        prompt = torch.tensor([p.prefix_ids for p in batch], dtype=torch.long, device=device)
        generated = model.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            greedy=greedy,
            eos_id=tokenizer.eos_id(),
        )
        # Strip the prompt: keep only what the model actually produced.
        for row in generated[:, prompt.shape[1] :].tolist():
            outputs.append(tokenizer.decode(row))

    return outputs


#: The decoding settings the assignment asks for, as (label, kwargs) pairs.
DECODING_SETTINGS: tuple[tuple[str, dict], ...] = (
    ("greedy", {"greedy": True}),
    ("temperature=0.5", {"greedy": False, "temperature": 0.5}),
    ("temperature=1.0", {"greedy": False, "temperature": 1.0}),
    ("temperature=1.5", {"greedy": False, "temperature": 1.5}),
)
