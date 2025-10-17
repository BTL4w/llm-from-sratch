import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        output = self.scale * normalized + self.shift
        return output


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        pi_constant = torch.tensor(2.0 / torch.pi)
        cube_term = 0.044715 * torch.pow(x, 3)
        inner = torch.sqrt(pi_constant) * (x + cube_term)
        tanh_result = torch.tanh(inner)
        return 0.5 * x * (1 + tanh_result)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden_dim = cfg["emb_dim"] * 4
        self.fc1 = nn.Linear(cfg["emb_dim"], hidden_dim)
        self.activation = GELU()
        self.fc2 = nn.Linear(hidden_dim, cfg["emb_dim"])

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_out = d_out
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        
        causal_mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
        self.register_buffer("mask", causal_mask)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        queries = queries.view(batch_size, seq_length, self.num_heads, self.head_dim)
        keys = keys.view(batch_size, seq_length, self.num_heads, self.head_dim)
        values = values.view(batch_size, seq_length, self.num_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attention_scores = queries @ keys.transpose(2, 3)
        
        mask_bool = self.mask.bool()[:seq_length, :seq_length]
        attention_scores.masked_fill_(mask_bool, -torch.inf)

        scaling_factor = keys.shape[-1] ** 0.5
        attention_weights = torch.softmax(attention_scores / scaling_factor, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context = attention_weights @ values
        context = context.transpose(1, 2)
        
        context = context.contiguous().view(batch_size, seq_length, self.d_out)
        output = self.out_proj(context)

        return output


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        
        self.attention = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.feed_forward = FeedForward(cfg)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.dropout = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.feed_forward(x)
        x = self.dropout(x)
        x = x + residual

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        vocab_size = cfg["vocab_size"]
        emb_dim = cfg["emb_dim"]
        n_layers = cfg["n_layers"]
        
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(cfg["context_length"], emb_dim)
        self.embedding_dropout = nn.Dropout(cfg["drop_rate"])

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(n_layers)]
        )

        self.final_norm = LayerNorm(emb_dim)
        self.output_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, input_ids):
        batch_size, sequence_length = input_ids.shape
        
        token_embeddings = self.token_embedding(input_ids)
        positions = torch.arange(sequence_length, device=input_ids.device)
        position_embeddings = self.position_embedding(positions)
        
        embeddings = token_embeddings + position_embeddings
        x = self.embedding_dropout(embeddings)
        
        x = self.transformer_blocks(x)
        x = self.final_norm(x)
        logits = self.output_head(x)
        
        return logits

