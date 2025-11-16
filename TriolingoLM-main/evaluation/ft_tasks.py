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
import re
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
BASE_DIR = Path("/scratch/aditya.mishra/lma")
FINETUNING_DATASET_PATH = BASE_DIR / "finetuning_datasets"
MODEL_TO_EVAL_PATH = (
    BASE_DIR / "models" / "deepseek-v3-150m-multilingual" / "final_model"
)

PER_DEVICE_EVAL_BATCH_SIZE = 8
MODEL_MAX_LENGTH = 1024
TEST_FILES_TO_EVALUATE = {
    "Combined": FINETUNING_DATASET_PATH / "combined/test.jsonl",
    "Date Format Change": FINETUNING_DATASET_PATH / "date_format_change/test.jsonl",
    "String Concatenation (Coherent)": FINETUNING_DATASET_PATH
    / "string_concatenation/test_coherent.jsonl",
    "String Concatenation (Random)": FINETUNING_DATASET_PATH
    / "string_concatenation/test_random.jsonl",
}


def calculate_accuracy(model, tokenizer, test_dataset):
    """
    Calculates the accuracy by generating responses and comparing them
    to the ground truth assistant responses.
    """
    correct_predictions = 0
    total_samples = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with torch.no_grad():
        for item in tqdm(test_dataset, desc="Calculating Accuracy"):
            total_samples += 1
            ground_truth_text = item["messages"][-1]["content"].strip()
            prompt_messages = item["messages"][:-1]
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )

            inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
            output_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=100,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=False,
            )

            generated_text = tokenizer.decode(
                output_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
            )

            predicted_text = generated_text.strip()
            if predicted_text.lower() == ground_truth_text.lower():
                correct_predictions += 1

    accuracy = (correct_predictions / total_samples) * 100 if total_samples > 0 else 0
    return accuracy, total_samples


def run_evaluation(model, tokenizer, test_file_path: Path):
    """
    Performs both loss/perplexity evaluation and accuracy calculation.
    """
    raw_test_dataset = load_dataset(
        "json", data_files=str(test_file_path), split="train"
    )
    # We need two versions of the dataset:
    # 1. A tokenized version for loss/perplexity calculation
    # 2. The raw dataset for accuracy calculation (to extract ground truth)

    def tokenize_for_loss(examples):
        formatted_texts = [
            tokenizer.apply_chat_template(
                msg_list, tokenize=False, add_generation_prompt=False
            )
            for msg_list in examples["messages"]
        ]
        return tokenizer(formatted_texts, truncation=True, max_length=MODEL_MAX_LENGTH)

    # Tokenize for loss calculation
    tokenized_test_dataset_for_loss = raw_test_dataset.map(
        tokenize_for_loss,
        batched=True,
        remove_columns=raw_test_dataset.features.keys(),
        num_proc=4,
    )
    print("Dataset for loss calculation tokenized successfully.")

    # Run loss and perp
    eval_args = TrainingArguments(
        output_dir="./eval_output_temp",
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        report_to="none",
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=tokenized_test_dataset_for_loss,
        data_collator=data_collator,
    )
    results = trainer.evaluate()
    eval_loss = results.get("eval_loss")
    if eval_loss is not None:
        results["perplexity"] = math.exp(eval_loss)

    # Run accuracy
    accuracy, num_samples = calculate_accuracy(model, tokenizer, raw_test_dataset)
    results["accuracy"] = accuracy
    results["total_samples"] = num_samples

    return results


DEEPSEEK_V3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "User: {{ message['content'] }}\n\n"
    "{% elif message['role'] == 'assistant' %}"
    "Assistant: {{ message['content'] }}{{ eos_token }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "Assistant:"
    "{% endif %}"
)


def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_TO_EVAL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_TO_EVAL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"
        print("Tokenizer pad_token set to <pad>.")

    tokenizer.chat_template = DEEPSEEK_V3_CHAT_TEMPLATE
    print("Tokenizer loaded with chat template.")

    all_results = {}
    for name, path in TEST_FILES_TO_EVALUATE.items():
        if not path.exists():
            print(f"Warning: Test file not found at {path}. Skipping.")
            continue
        metrics = run_evaluation(model, tokenizer, path)
        if metrics:
            all_results[name] = metrics

    print("FINAL EVALUATION SUMMARY")
    print(
        f"{'Test Dataset':<45} | {'Eval Loss':>15} | {'Perplexity':>15} | {'Accuracy':>10}"
    )
    for name, metrics in all_results.items():
        loss = metrics.get("eval_loss", "N/A")
        perplexity = metrics.get("perplexity", "N/A")
        accuracy = metrics.get("accuracy", "N/A")

        if isinstance(loss, float):
            loss = f"{loss:.4f}"
        if isinstance(perplexity, float):
            perplexity = f"{perplexity:.4f}"
        if isinstance(accuracy, float):
            accuracy = f"{accuracy:.2f}%"

        print(f"{name:<45} | {loss:>15} | {perplexity:>15} | {accuracy:>10}")

    print("Evaluation done.")


if __name__ == "__main__":
    main()
