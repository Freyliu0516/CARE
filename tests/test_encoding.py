from types import SimpleNamespace

import pytest
import torch

from cross import encode_raw_texts, masked_mean_pool


def test_masked_mean_ignores_padding_and_rejects_empty_sequences():
    states = torch.tensor([[[1., 2.], [3., 6.], [float("nan"), float("nan")]]])
    mask = torch.tensor([[1, 1, 0]])
    torch.testing.assert_close(masked_mean_pool(states, mask), torch.tensor([[2., 4.]]))
    with pytest.raises(ValueError, match="valid token"):
        masked_mean_pool(states, torch.zeros_like(mask))


def test_frozen_encoding_preserves_raw_text_and_batches():
    seen = []
    class Tokenizer:
        def __call__(self, texts, **options):
            seen.extend(texts)
            assert options["max_length"] == 192
            return {"input_ids": torch.tensor([[1, 3, 0]] * len(texts)),
                    "attention_mask": torch.tensor([[1, 1, 0]] * len(texts))}

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, input_ids, attention_mask, **options):
            assert not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(last_hidden_state=input_ids.float()[..., None] * self.weight)

    encoder = Encoder()
    result = encode_raw_texts(encoder, Tokenizer(), ["raw text", "second", "third"],
                              batch_size=2, max_length=192)
    assert seen == ["raw text", "second", "third"]
    torch.testing.assert_close(result, torch.full((3, 1), 2.))
    assert not encoder.weight.requires_grad and result.device.type == "cpu"
