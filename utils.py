import torch
import numpy as np
import pandas as pd
import requests
import zipfile
import os
from pathlib import Path


def assign(target, source):
    if target.shape != source.shape:
        raise ValueError(f"Shape mismatch. Target: {target.shape}, Source: {source.shape}")
    return torch.nn.Parameter(torch.tensor(source))


def load_weights_into_gpt(model, params):
    model.position_embedding.weight = assign(model.position_embedding.weight, params['wpe'])
    model.token_embedding.weight = assign(model.token_embedding.weight, params['wte'])

    num_blocks = len(params["blocks"])
    for block_idx in range(num_blocks):
        block_params = params["blocks"][block_idx]
        current_block = model.transformer_blocks[block_idx]
        
        qkv_weights = block_params["attn"]["c_attn"]["w"]
        query_w, key_w, value_w = np.split(qkv_weights, 3, axis=-1)
        
        current_block.attention.W_query.weight = assign(
            current_block.attention.W_query.weight, query_w.T)
        current_block.attention.W_key.weight = assign(
            current_block.attention.W_key.weight, key_w.T)
        current_block.attention.W_value.weight = assign(
            current_block.attention.W_value.weight, value_w.T)

        qkv_biases = block_params["attn"]["c_attn"]["b"]
        query_b, key_b, value_b = np.split(qkv_biases, 3, axis=-1)
        
        current_block.attention.W_query.bias = assign(
            current_block.attention.W_query.bias, query_b)
        current_block.attention.W_key.bias = assign(
            current_block.attention.W_key.bias, key_b)
        current_block.attention.W_value.bias = assign(
            current_block.attention.W_value.bias, value_b)

        current_block.attention.out_proj.weight = assign(
            current_block.attention.out_proj.weight,
            block_params["attn"]["c_proj"]["w"].T)
        current_block.attention.out_proj.bias = assign(
            current_block.attention.out_proj.bias,
            block_params["attn"]["c_proj"]["b"])

        current_block.feed_forward.fc1.weight = assign(
            current_block.feed_forward.fc1.weight,
            block_params["mlp"]["c_fc"]["w"].T)
        current_block.feed_forward.fc1.bias = assign(
            current_block.feed_forward.fc1.bias,
            block_params["mlp"]["c_fc"]["b"])
        current_block.feed_forward.fc2.weight = assign(
            current_block.feed_forward.fc2.weight,
            block_params["mlp"]["c_proj"]["w"].T)
        current_block.feed_forward.fc2.bias = assign(
            current_block.feed_forward.fc2.bias,
            block_params["mlp"]["c_proj"]["b"])

        current_block.norm1.scale = assign(
            current_block.norm1.scale, block_params["ln_1"]["g"])
        current_block.norm1.shift = assign(
            current_block.norm1.shift, block_params["ln_1"]["b"])
        current_block.norm2.scale = assign(
            current_block.norm2.scale, block_params["ln_2"]["g"])
        current_block.norm2.shift = assign(
            current_block.norm2.shift, block_params["ln_2"]["b"])

    model.final_norm.scale = assign(model.final_norm.scale, params["g"])
    model.final_norm.shift = assign(model.final_norm.shift, params["b"])
    model.output_head.weight = assign(model.output_head.weight, params["wte"])


def text_to_token_ids(text, tokenizer):
    tokens = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    token_tensor = torch.tensor(tokens).unsqueeze(0)
    return token_tensor


def token_ids_to_text(token_ids, tokenizer):
    flattened = token_ids.squeeze(0)
    decoded_text = tokenizer.decode(flattened.tolist())
    return decoded_text


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return

    print(f"Downloading data from {url}...")
    response = requests.get(url, verify=False)
    
    with open(zip_path, "wb") as file:
        file.write(response.content)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extracted_path)

    original_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_path, data_file_path)
    
    print(f"File downloaded and saved as {data_file_path}")


def balance_df(dataframe):
    min_count = dataframe['Label'].value_counts().min()
    
    ham_samples = dataframe[dataframe['Label'] == 'ham'].sample(min_count, random_state=42)
    spam_samples = dataframe[dataframe['Label'] == 'spam']
    
    balanced = pd.concat([ham_samples, spam_samples])
    return balanced


def random_split(dataframe, train_ratio, val_ratio):
    shuffled = dataframe.sample(frac=1, random_state=123).reset_index(drop=True)
    
    total_size = len(shuffled)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    
    train_end_idx = train_size
    val_end_idx = train_size + val_size
    
    train_set = shuffled[:train_end_idx]
    val_set = shuffled[train_end_idx:val_end_idx]
    test_set = shuffled[val_end_idx:]
    
    return train_set, val_set, test_set

