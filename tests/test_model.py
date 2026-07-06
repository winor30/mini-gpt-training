import torch

from mini_gpt_training.model import GPTConfig, GPTLanguageModel


def small_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=50_257,
        context_length=8,
        n_layers=1,
        d_model=16,
        n_heads=4,
        d_ff=32,
        dropout=0.0,
    )


def test_gpt_forward_returns_batch_seq_vocab_logits() -> None:
    model = GPTLanguageModel(small_config())
    input_ids = torch.randint(0, 50_257, (2, 5))

    logits, loss = model(input_ids)

    assert logits.shape == (2, 5, 50_257)
    assert loss is None


def test_causal_attention_does_not_change_past_logits_when_future_tokens_change() -> None:
    torch.manual_seed(0)
    model = GPTLanguageModel(small_config())
    model.eval()
    original = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 99, 100, 101]])

    with torch.no_grad():
        original_logits, _ = model(original)
        changed_logits, _ = model(changed_future)

    torch.testing.assert_close(original_logits[:, 0, :], changed_logits[:, 0, :])
