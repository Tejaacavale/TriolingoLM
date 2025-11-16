from unsloth import FastLanguageModel
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import TrainingArguments, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
import os
from datasets import Dataset
from transformers import EarlyStoppingCallback

# Documentation - https://huggingface.co/docs/trl/v0.9.6/en/sft_trainer#train-on-completions-only
# https://huggingface.co/docs/trl/en/sft_trainer#train-on-completion-only
# https://huggingface.co/docs/trl/en/sft_trainer#train-adapters-with-peft
# https://www.reddit.com/r/unsloth/comments/1mtyucz/promptcompletion_instruction_tuning_issue/

# Config
random_seed = 42
BASE_DIR = Path("/scratch/aditya.mishra/lma")
WANDB_PROJECT = "lma_mini_project"
WANDB_RUN_NAME = "lora_string_concatenation_wo_quotes"

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_DIR"] = str(BASE_DIR / "wandb")
os.environ["WANDB_CACHE_DIR"] = str(BASE_DIR / "wandb_cache")
os.environ["HF_DATASETS_CACHE"] = str(BASE_DIR / "cache/hf_datasets")
os.environ["HF_METRICS_CACHE"] = str(BASE_DIR / "cache/hf_metrics")

DATASET_DIR = BASE_DIR / "finetuning_datasets" / "string_concatenation_qa" 
CHECKPOINT_PATH = BASE_DIR / "models" / "deepseek-v3-150m-multilingual" / "final_model"
OUTPUT_DIR = BASE_DIR / "models" / WANDB_RUN_NAME
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load tokenizer and add qa special tokens
print(f"Loading tokenizer from: {CHECKPOINT_PATH}")
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
tokenizer.add_special_tokens({"additional_special_tokens": ["<q>", "</q>", "<a>", "</a>"]})
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<pad>"
    print("Tokenizer `pad_token` set to <pad>.")

print(f"Loading base model from: {CHECKPOINT_PATH}")
# Load the base model without PEFT layers.
model, _ = FastLanguageModel.from_pretrained(
    model_name=str(CHECKPOINT_PATH),
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=False,
)
model.resize_token_embeddings(len(tokenizer))

# <a>Answer</a> is used for loss calculation. Rest is masked.
def parse_qa_line(line: str):
    """Split a single line of <q>question</q><a>answer</a> into prompt and completion."""
    try:
        q_start = line.index("<q>") + len("<q>")
        q_end = line.index("</q>")
        a_start = line.index("<a>")
        prompt = line[q_start:q_end].strip()
        completion = line[a_start:].strip()
        return {"prompt": f"<q>{prompt}</q>", "completion": completion}
    except ValueError:
        print("l59 ERROR!")
        return {"prompt": line, "completion": ""}

def load_and_parse_dataset(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    parsed = [parse_qa_line(line) for line in lines if line.strip()]
    return Dataset.from_list(parsed)

print(f"Loading dataset from: {DATASET_DIR}")
train_dataset = load_and_parse_dataset(DATASET_DIR / "train.txt")
val_dataset = load_and_parse_dataset(DATASET_DIR / "validation.txt")

# def formatting_func(example):
#     return [f"{example['prompt']}{example['completion']}"]
def formatting_func(example):
    return {"text": f"{example['prompt']}{example['completion']}"}

# Configure LoRA using peft.LoraConfig
# peft_config = LoraConfig(
#     r=16,
#     lora_alpha=16,
#     target_modules=[
#         "q_proj", "k_proj", "v_proj", "o_proj",
#         "gate_proj", "up_proj", "down_proj",
#     ],
#     lora_dropout=0,
#     bias="none",
#     task_type="CAUSAL_LM",
# )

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
    random_state=random_seed,
)
# Hyperparameters calculation
TOTAL_SAMPLES = 4800 # = number of samples in combined_qa/train.txt
BATCH_SIZE = 32
GAS=1
EFFECTIVE_BS = BATCH_SIZE*GAS
NUM_EPOCHS = 100
MAX_STEPS = int(NUM_EPOCHS * TOTAL_SAMPLES / EFFECTIVE_BS)
SAVE_STEPS = int(TOTAL_SAMPLES / EFFECTIVE_BS)
EVAL_STEPS = int(TOTAL_SAMPLES / (EFFECTIVE_BS * 2))

print(f"BATCH_SIZE = {BATCH_SIZE}")
print(f"MAX_STEPS = {MAX_STEPS}")
print(f"SAVE_STEPS = {SAVE_STEPS}")
print(f"EVAL_STEPS = {EVAL_STEPS}\n")

training_arguments = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GAS,
    learning_rate=2e-4,
    max_steps=MAX_STEPS,
    # Scheduler and Optimizer
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="adamw_8bit",
    weight_decay=0.01,
    # Efficiency
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    # Checkpointing & Evaluation
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=4,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    # Logging
    logging_steps=20,
    report_to="wandb",
    run_name=WANDB_RUN_NAME,
    seed=random_seed,
)

# necessary for computing completion loss only
sft_config = SFTConfig(
    completion_only_loss=True,
    max_length=1024,
    packing=False, # can not pack when using response template
)

train_dataset = train_dataset.map(formatting_func, num_proc=2)
val_dataset = val_dataset.map(formatting_func, num_proc=2)

print(train_dataset[0])
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    # Using the standard TrainingArguments object now
    args=training_arguments,
    # Datasets
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    # Pass the peft_config directly to SFTTrainer
    # peft_config=peft_config,
    sft_config=sft_config,
    # formatting_func=formatting_func,
    dataset_num_proc=2,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

print("Starting fine-tuning...")
trainer.train()
print("Fine-tuning complete")

# Save final lora adapters
FINAL_MODEL_DIR = OUTPUT_DIR / "final_lora"
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
trainer.save_model(str(FINAL_MODEL_DIR)) # Use trainer.save_model for saving
tokenizer.save_pretrained(str(FINAL_MODEL_DIR))
print(f"Saved LoRA adapters to: {FINAL_MODEL_DIR}")