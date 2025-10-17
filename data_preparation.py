import os
import urllib.request
import pandas as pd
from pathlib import Path
from utils import download_and_unzip_spam_data, balance_df, random_split


def download_verdict_text(file_path="the-verdict.txt"):
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
    
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return content
    
    print(f"Downloading text from {url}...")
    with urllib.request.urlopen(url) as response:
        content = response.read().decode('utf-8')
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    print(f"Text saved to {file_path}")
    return content


def prepare_spam_data(data_file_path):
    dataset_url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_filename = "sms_spam_collection.zip"
    extract_dir = "sms_spam_collection"
    final_data_path = Path(extract_dir) / "SMSSpamCollection.tsv"
    
    download_and_unzip_spam_data(dataset_url, zip_filename, extract_dir, final_data_path)
    
    dataframe = pd.read_csv(final_data_path, sep="\t", header=None, names=['Label', 'Text'])
    
    balanced_data = balance_df(dataframe)
    
    label_mapping = {"ham": 0, "spam": 1}
    balanced_data["Label"] = balanced_data["Label"].map(label_mapping)
    
    train_data, val_data, test_data = random_split(balanced_data, 0.7, 0.1)
    
    train_data.to_csv("train.csv", index=False)
    val_data.to_csv("validation.csv", index=False)
    test_data.to_csv("test.csv", index=False)
    
    print("Data preparation complete!")
    return train_data, val_data, test_data

