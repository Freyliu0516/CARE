"""Frozen raw-text encoding and masked mean pooling, Eq. (7)."""

import torch


def masked_mean_pool(hidden_states, attention_mask):
    """Pool [batch, tokens, width] states over valid tokens; return float32."""
    if hidden_states.ndim != 3 or attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError("hidden states and attention mask must align")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise ValueError("attention mask must contain zeros and ones")
    mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
    counts = mask.sum(dim=1, keepdim=True)
    if bool((counts == 0).any()):
        raise ValueError("each sequence must have at least one valid token")
    values = hidden_states.float().masked_fill(~mask[..., None], 0)
    if not torch.isfinite(values).all():
        raise ValueError("valid token states must be finite")
    return values.sum(dim=1) / counts


@torch.inference_mode()
def encode_raw_texts(model, tokenizer, texts, batch_size=32, max_length=256, device=None):
    """Encode raw strings using a caller-supplied frozen model and tokenizer.

    Pass a backbone returning last_hidden_state, or a language model returning
    hidden_states. No label, rationale, or chat template is added. This function
    puts the model in evaluation mode and disables its parameter gradients.
    The return value is a CPU float32 tensor. Load the model separately.
    """
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    texts = list(texts)
    if not texts or not all(isinstance(text, str) for text in texts):
        raise ValueError("texts must be a nonempty sequence of strings")
    model.eval().requires_grad_(False)
    if device is None:
        device = next(model.parameters()).device
    batches = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start+batch_size], padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        outputs = model(**tokens, output_hidden_states=True, return_dict=True)
        states = getattr(outputs, "last_hidden_state", None)
        if states is None:
            states = outputs.hidden_states[-1]
        batches.append(masked_mean_pool(states, tokens["attention_mask"]).cpu())
    return torch.cat(batches, dim=0)
