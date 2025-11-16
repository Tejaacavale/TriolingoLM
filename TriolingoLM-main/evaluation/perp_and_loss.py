import os
import torch
import math
import json
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from pathlib import Path

BASE_DIR = Path("/scratch/aditya.mishra/lma")
PROCESSED_DATASET_PATH = BASE_DIR / "processed_nepali"
MODEL_TO_EVAL_PATH = BASE_DIR / "models" / "deepseek-v3-150m-multilingual" / "final_model"
TEST_FILE_PATH = PROCESSED_DATASET_PATH / "test.jsonl"

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
PER_DEVICE_EVAL_BATCH_SIZE = 8
MODEL_MAX_LENGTH = 1024

def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_TO_EVAL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_TO_EVAL_PATH)
    # Ensure pad token is set if it's missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
        )

    # load the dataset into memory
    raw_test_dataset = load_dataset("json", data_files=str(TEST_FILE_PATH), split="train")
    tokenized_test_dataset = raw_test_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=list(raw_test_dataset.features.keys()),
        num_proc=4,
    )
    eval_args = TrainingArguments(
        output_dir="./eval_output_temp", # Temporary directory for logs
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=tokenized_test_dataset,
        data_collator=data_collator,
    )

    results = trainer.evaluate()
    eval_loss = results.get("eval_loss")
    
    if eval_loss is not None:
        perplexity = math.exp(eval_loss)
        results["perplexity"] = perplexity
    else:
        print("Warning: 'eval_loss' not found in evaluation results.")

    print("Evaluation Metrics: ")
    print(json.dumps(results, indent=2))
    print(f"  - Eval Loss ({eval_loss:.4f}).")
    if "perplexity" in results:
        print(f"  - Perplexity ({results['perplexity']:.4f}).")

if __name__ == "__main__":
    main()