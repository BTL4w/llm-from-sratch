import torch


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    model.eval()

    tokens = tokenizer.encode(text)
    context_length = model.position_embedding.weight.shape[0]

    if max_length is not None:
        max_len = min(max_length, context_length)
    else:
        max_len = context_length
    
    tokens = tokens[:max_len]

    num_padding = max_len - len(tokens)
    padded_tokens = tokens + [pad_token_id] * num_padding
    
    input_tensor = torch.tensor(padded_tokens, device=device).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        last_token_logits = output[:, -1, :]
    
    prediction = torch.argmax(last_token_logits, dim=-1).item()

    return "spam" if prediction == 1 else "not spam"

