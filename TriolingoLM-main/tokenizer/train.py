import sentencepiece as spm
import json
import os
from tqdm import tqdm


def prepare_data_for_tokenizer(jsonl_path, output_txt_path, num_lines, text_key="text"):
    """
    Extracts text from a JSONL file and writes it to a temporary text file
    """
    print(f"Reading up to {num_lines} lines from {jsonl_path}...")
    count = 0
    with open(jsonl_path, "r", encoding="utf-8") as infile, open(
        output_txt_path, "w", encoding="utf-8"
    ) as outfile:
        progress_bar = tqdm(infile, total=num_lines, desc="Preparing training data")

        for line in progress_bar:
            if count >= num_lines:
                # wanted number of lines reached
                progress_bar.close()
                break
            try:
                data = json.loads(line)
                text = data.get(text_key, "")
                if text:
                    outfile.write(text + "\n")
                    count += 1
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed JSON line: {line.strip()}")
    print(f"Finished preparing data. {count} lines written to {output_txt_path}.")


def train_sentencepiece_tokenizer():
    """
    Main function to train the SentencePiece BPE tokenizer.
    """
    input_jsonl_path = "/scratch/aditya.mishra/lma/processed_combined/train.jsonl"
    temp_txt_path = "temp_training_data.txt"
    model_prefix = "multilingual_bpe_tokenizer"
    vocab_size = 64_000

    # 4_573_914 lines = approx 3B tokens
    # hence, select number of lines accounting for 500M tokens
    num_lines_to_train = 763_000

    text_json_key = "text"
    prepare_data_for_tokenizer(
        input_jsonl_path, temp_txt_path, num_lines_to_train, text_json_key
    )

    spm_command = (
        f"--input={temp_txt_path} "
        f"--model_prefix={model_prefix} "
        f"--model_type=bpe "
        f"--vocab_size={vocab_size} "
        f"--character_coverage=0.99995 "  # increased for large character sets in devanagari
        f"--pad_id=0 "
        f"--unk_id=1 "
        f"--bos_id=2 "
        f"--eos_id=3 "
        f"--user_defined_symbols=<pad>"
    )

    spm.SentencePieceTrainer.Train(spm_command)
    print(f"Model saved as '{model_prefix}.model'.")
    if os.path.exists(temp_txt_path):
        os.remove(temp_txt_path)

if __name__ == "__main__":
    train_sentencepiece_tokenizer()
