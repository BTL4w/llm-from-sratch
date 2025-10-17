import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd


class GPTDataset(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        self.inputs = []
        self.targets = []

        encoded_tokens = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
        total_tokens = len(encoded_tokens)

        for i in range(0, total_tokens - max_length, stride):
            end_idx = i + max_length
            input_sequence = encoded_tokens[i:end_idx]
            target_sequence = encoded_tokens[i+1:end_idx+1]

            self.inputs.append(torch.tensor(input_sequence))
            self.targets.append(torch.tensor(target_sequence))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.dataframe = pd.read_csv(csv_file)
        self.pad_token = pad_token_id

        self.encoded_texts = []
        for text in self.dataframe["Text"]:
            tokens = tokenizer.encode(text)
            self.encoded_texts.append(tokens)

        if max_length is None:
            self.max_length = self._find_max_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [tokens[:max_length] for tokens in self.encoded_texts]

        self._pad_sequences()

    def _find_max_length(self):
        return max(len(tokens) for tokens in self.encoded_texts)

    def _pad_sequences(self):
        padded_texts = []
        for tokens in self.encoded_texts:
            padding_length = self.max_length - len(tokens)
            padded = tokens + [self.pad_token] * padding_length
            padded_texts.append(padded)
        self.encoded_texts = padded_texts

    def __getitem__(self, idx):
        tokens = self.encoded_texts[idx]
        label = self.dataframe.iloc[idx]["Label"]
        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self):
        return len(self.dataframe)


def create_dataloader_v1(text, batch_size=4, max_length=128, stride=128, 
                         shuffle=True, drop_last=True, num_workers=2):
    import tiktoken
    
    tokenizer = tiktoken.get_encoding('gpt2')
    dataset = GPTDataset(text, tokenizer, max_length, stride)
    
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        drop_last=drop_last, 
        num_workers=num_workers
    )
    
    return loader

