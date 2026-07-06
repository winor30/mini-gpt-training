import torch

from mini_gpt_training.model import GPTConfig, GPTLanguageModel
from mini_gpt_training.sample import sample_text
from mini_gpt_training.train import TrainingState, save_checkpoint


def test_sample_text_loads_checkpoint_and_generates_tokens(tmp_path) -> None:
    config = GPTConfig(
        vocab_size=50_257,
        context_length=16,
        n_layers=1,
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model = GPTLanguageModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    checkpoint_path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        training_state=TrainingState(step=1, consumed_tokens=16),
    )

    result = sample_text(
        checkpoint_path,
        prompt="Hello",
        max_new_tokens=4,
        seed=0,
        model_config=config,
    )

    assert result.prompt == "Hello"
    assert result.device in {"cpu", "cuda"}
    assert len(result.token_ids) > 4
    assert result.generated_text
