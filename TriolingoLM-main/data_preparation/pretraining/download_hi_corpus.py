import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


os.environ["CUDA_VISIBLE_DEVICES"] = "1"  
BASE_OUTPUT_DIR = "/scratch/aditya.mishra/lma/raw"
OUTPUT_FILE = os.path.join(BASE_OUTPUT_DIR, "sangraha_hin_verified_subset.jsonl")
TOKENIZER_NAME = "google/mt5-base"
TARGET_TOKENS = 1_200_000_000
WRITE_BUFFER_SIZE = 1000


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    dataset = load_dataset(
        "ai4bharat/sangraha",
        data_dir="verified/hin",
        streaming=True,
        split="train"
    )
    token_count = 0
    buffer = []
    pbar = tqdm(total=TARGET_TOKENS, unit="tokens", desc="Processing Hindi")
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)


    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for example in dataset:
            text = example.get("text", "")
            if not text.strip():
                continue

            num_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            record = {"text": text}
            buffer.append(json.dumps(record, ensure_ascii=False))

            token_count += num_tokens
            pbar.update(num_tokens)

            if len(buffer) >= WRITE_BUFFER_SIZE:
                f.write("\n".join(buffer) + "\n")
                f.flush()
                buffer = []

            if token_count >= TARGET_TOKENS:
                print("\nTarget token count reached. Stopping.")
                break

        if buffer:
            f.write("\n".join(buffer) + "\n")
    pbar.close()
    print(f"Total tokens saved: {token_count:,}")
    print(f"Dataset subset saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()