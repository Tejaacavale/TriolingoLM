import sentencepiece as spm
import json
import numpy as np
from tqdm import tqdm
import os

TOKENIZER_MODEL_PATH = (
    "/scratch/aditya.mishra/lma/tokenizer/multilingual_bpe_tokenizer.model"
)
VALIDATION_FILE_PATH = "/scratch/aditya.mishra/lma/processed_combined/validation.jsonl"
TEXT_JSON_KEY = "text"
MAX_MISMATCH_EXAMPLES = 5  # for debugging


def analyze_tokenizer_performance():
    """
    Calculates reconstruction accuracy, over the entire validation set.
    """
    print(f"Loading tokenizer model from: {TOKENIZER_MODEL_PATH}")
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_MODEL_PATH)

    total_samples = 0
    total_tokens = 0
    total_chars = 0
    total_unknowns = 0
    perfectly_reconstructed_count = 0
    compression_ratios = []
    mismatch_examples = []

    print(f"Analyzing validation file: {VALIDATION_FILE_PATH}")
    with open(VALIDATION_FILE_PATH, "r", encoding="utf-8") as f:
        num_lines = sum(1 for line in f)

    with open(VALIDATION_FILE_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=num_lines, desc="Processing samples"):
            data = json.loads(line)
            text = data.get(TEXT_JSON_KEY)

            if text and isinstance(text, str) and len(text) > 0:
                total_samples += 1
                total_chars += len(text)

                encoded_ids = sp.encode_as_ids(text)
                num_tokens = len(encoded_ids)
                total_tokens += num_tokens
                total_unknowns += encoded_ids.count(sp.unk_id())
                compression_ratios.append(num_tokens / len(text))

                decoded_text = sp.decode(encoded_ids)
                if text == decoded_text:
                    perfectly_reconstructed_count += 1
                else:
                    if len(mismatch_examples) < MAX_MISMATCH_EXAMPLES:
                        mismatch_examples.append(
                            {"original": text, "decoded": decoded_text}
                        )

    if total_samples == 0:
        print("No valid samples found in the validation file.")
        return

    avg_compression_ratio = np.mean(compression_ratios)
    std_compression_ratio = np.std(compression_ratios)
    avg_tokens_per_sample = total_tokens / total_samples
    percentage_unknowns = (
        (total_unknowns / total_tokens) * 100 if total_tokens > 0 else 0
    )
    reconstruction_accuracy = (perfectly_reconstructed_count / total_samples) * 100

    # Output
    print(f"Processed {total_samples:,} samples from '{VALIDATION_FILE_PATH}'\n")

    print("OVERALL TOKENIZATION STATS")
    print(f"  Total Tokens Generated: {total_tokens:,}")
    print(f"  Total Characters: {total_chars:,}")
    print(f"  Average Tokens/Sample: {avg_tokens_per_sample:.2f}\n")

    print("UNKNOWN TOKEN ANALYSIS")
    print(f"  Total '<unk>' Tokens: {total_unknowns:,}")
    print(f"  Percentage of Unknowns: {percentage_unknowns:.6f}%\n")

    print("COMPRESSION ANALYSIS")
    print(f"  Avg. Compression Ratio: {avg_compression_ratio:.4f} (tokens/char)")
    print(f"  Std. Dev. of Ratio: {std_compression_ratio:.4f}\n")

    print("RECONSTRUCTION ACCURACY")
    print(f"  Perfectly Reconstructed: {perfectly_reconstructed_count:,} / {total_samples:,}")
    print(f"  Accuracy: {reconstruction_accuracy:.4f}%\n")

    if mismatch_examples:
        print(f"FIRST {len(mismatch_examples)} MISMATCH EXAMPLES (Original -> Decoded)")
        for i, example in enumerate(mismatch_examples, 1):
            print(f"  {i}. {repr(example['original'])} -> {repr(example['decoded'])}")


if __name__ == "__main__":
    analyze_tokenizer_performance()
