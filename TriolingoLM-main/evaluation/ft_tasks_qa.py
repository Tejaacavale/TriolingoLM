from unsloth import FastLanguageModel
import os
import torch
import math
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
BASE_DIR = Path("/scratch/aditya.mishra/lma")
FINETUNING_DATASET_PATH = BASE_DIR / "finetuning_datasets" / "combined_qa"
BASE_MODEL_PATH = BASE_DIR / "models/deepseek-v3-150m-multilingual/final_model"  # Base model used for LoRA
LORA_CHECKPOINT_PATH = BASE_DIR / "models/lora_qa/checkpoint-1350"

PER_DEVICE_EVAL_BATCH_SIZE = 8
MODEL_MAX_LENGTH = 1024

TEST_FILES_TO_EVALUATE = {
    "Combined QA": FINETUNING_DATASET_PATH / "test.txt",
}

# --- Helpers for Q&A Parsing ---
def parse_qa_line(line: str):
    try:
        q_start = line.index("<q>") + len("<q>")
        q_end = line.index("</q>")
        a_start = line.index("<a>") + len("<a>")
        a_end = line.index("</a>")
        question = line[q_start:q_end].strip()
        answer = line[a_start:a_end].strip()
        return {"question": question, "answer": answer}
    except ValueError:
        return {"question": line.strip(), "answer": ""}

def load_qa_dataset(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    parsed = [parse_qa_line(line) for line in lines if line.strip()]
    return Dataset.from_list(parsed)

# --- Accuracy Calculation ---
def calculate_accuracy(model, tokenizer, dataset, device="cuda"):
    model.eval()
    total_correct = 0
    total_samples = 0

    for example in tqdm(dataset, desc="Calculating Accuracy"):
        # print(example)
        prompt_text = example["question"]
        target_text = example["answer"]

        # Tokenize input
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        # FORCE input_ids to long
        inputs["input_ids"] = inputs["input_ids"].long()
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"].long()

        # Generate output
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,  # greedy
        )

        # Decode generated output
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Compare with target
        if generated_text.strip() == target_text.strip():
            total_correct += 1
        total_samples += 1

    accuracy = total_correct / total_samples
    return accuracy, total_samples

# --- Evaluation ---
def run_evaluation(model, tokenizer, test_file_path: Path):
    print(f"\n--- Loading dataset: {test_file_path.name} ---")
    test_dataset = load_qa_dataset(test_file_path)

    # Tokenized dataset for loss/perplexity
    def tokenize_for_loss(example):
        text = f"<q>{example['question']}</q>{example['answer']}"
        return tokenizer(text, truncation=True, max_length=MODEL_MAX_LENGTH)
    
    tokenized_test_dataset_for_loss = test_dataset.map(
        tokenize_for_loss,
        remove_columns=test_dataset.features.keys(),
        num_proc=2,
    )

    # --- Loss / Perplexity ---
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
    results["perplexity"] = math.exp(eval_loss) if eval_loss is not None else None

    # --- Accuracy ---
    accuracy, total_samples = calculate_accuracy(model, tokenizer, test_dataset)
    results["accuracy"] = accuracy
    results["total_samples"] = total_samples

    return results

# --- Main ---
def main():
    if not BASE_MODEL_PATH.exists():
        print(f"Error: Base model not found at {BASE_MODEL_PATH}")
        return
    if not LORA_CHECKPOINT_PATH.exists():
        print(f"Error: LoRA checkpoint not found at {LORA_CHECKPOINT_PATH}")
        return

    print("--- Loading tokenizer ---")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<q>", "</q>", "<a>", "</a>"]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"

    print("--- Loading base model ---")
    model, _ = FastLanguageModel.from_pretrained(
        model_name=str(BASE_MODEL_PATH),
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=False
    )

    print("--- Loading LoRA adapters ---")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=True,
        pretrained_lora_path=str(LORA_CHECKPOINT_PATH)
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.float()

    all_results = {}
    for name, path in TEST_FILES_TO_EVALUATE.items():
        if not path.exists():
            print(f"Warning: Test file not found at {path}. Skipping.")
            continue
        metrics = run_evaluation(model, tokenizer, path)
        if metrics:
            all_results[name] = metrics

    print("\n" + "="*80)
    print(f"{'Test Dataset':<30} | {'Eval Loss':>10} | {'Perplexity':>12} | {'Accuracy':>10}")
    print("-"*80)
    for name, metrics in all_results.items():
        loss = metrics.get("eval_loss", "N/A")
        ppl = metrics.get("perplexity", "N/A")
        acc = metrics.get("accuracy", "N/A")
        if isinstance(loss, float): loss = f"{loss:.4f}"
        if isinstance(ppl, float): ppl = f"{ppl:.4f}"
        if isinstance(acc, float): acc = f"{acc:.2f}%"
        print(f"{name:<30} | {loss:>10} | {ppl:>12} | {acc:>10}")
    print("="*80)

if __name__ == "__main__":
    main()
