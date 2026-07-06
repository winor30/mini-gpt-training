from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import tiktoken

from mini_gpt_training.model import GPT2_SMALL_CONFIG, GPTConfig, GPTLanguageModel


@dataclass(frozen=True)
class SampleResult:
    prompt: str
    generated_text: str
    token_ids: tuple[int, ...]
    device: str


def load_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    model_config: GPTConfig = GPT2_SMALL_CONFIG,
    device: torch.device | None = None,
) -> GPTLanguageModel:
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTLanguageModel(model_config).to(resolved_device)
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_tokens(
    model: GPTLanguageModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")

    output = input_ids
    for _ in range(max_new_tokens):
        context = output[:, -model.config.context_length :]
        logits, _ = model(context)
        next_logits = logits[:, -1, :] / temperature
        if top_k is not None:
            values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], float("-inf"))
        probabilities = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        output = torch.cat((output, next_token), dim=1)
    return output


def sample_text(
    checkpoint_path: Path,
    *,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int = 0,
    encoding_name: str = "gpt2",
    model_config: GPTConfig = GPT2_SMALL_CONFIG,
) -> SampleResult:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoding = tiktoken.get_encoding(encoding_name)
    prompt_tokens = encoding.encode(prompt) or [encoding.eot_token]
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    model = load_model_from_checkpoint(checkpoint_path, model_config=model_config, device=device)
    sampled = generate_tokens(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    token_ids = tuple(int(token) for token in sampled[0].tolist())
    return SampleResult(
        prompt=prompt,
        generated_text=encoding.decode(list(token_ids)),
        token_ids=token_ids,
        device=str(device),
    )
