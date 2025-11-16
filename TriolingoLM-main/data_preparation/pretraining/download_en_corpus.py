import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

# Configuration
DATASET_NAME = "allenai/c4"
DATASET_CONFIG = "en"

TARGET_TOKENS = 1_500_000_000
OUTPUT_DIR = "data/raw/en"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "c4_en_1.5B_tokens_subset.jsonl")
TOKENIZER_NAME = "t5-base"

def main():
    """
    Downloads the English C4 dataset, processes it to meet a target token count,
    and saves it to a JSONL file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, streaming=True, split="train")

    token_count = 0
    pbar = tqdm(total=TARGET_TOKENS, unit="tokens", desc="Processing tokens")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for example in dataset:
            text = example.get("text", "")
            if not text.strip():
                continue

            num_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            record = {"text": text}
            f.write(json.dumps(record) + "\n")
            token_count += num_tokens
            pbar.update(num_tokens)

            if token_count >= TARGET_TOKENS:
                print("\nTarget token count reached. Stopping.")
                break
    pbar.close()
    print(f"Total tokens saved: {token_count:,}")
    print(f"Dataset subset saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()