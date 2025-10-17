import torch


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    generated_tokens = idx
    
    for _ in range(max_new_tokens):
        context = generated_tokens[:, -context_size:]
        
        with torch.no_grad():
            logits = model(context)
        
        last_token_logits = logits[:, -1, :]

        if top_k is not None:
            top_values, _ = torch.topk(last_token_logits, top_k)
            threshold = top_values[:, -1]
            neg_inf = torch.tensor(float("-inf"), device=last_token_logits.device)
            last_token_logits = torch.where(
                last_token_logits < threshold, 
                neg_inf, 
                last_token_logits
            )

        if temperature > 0.0:
            scaled_logits = last_token_logits / temperature
            probabilities = torch.softmax(scaled_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        else:
            next_token = torch.argmax(last_token_logits, dim=-1, keepdim=True)

        if eos_id is not None and next_token.item() == eos_id:
            break

        generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

    return generated_tokens

