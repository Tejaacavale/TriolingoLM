from unsloth import FastLanguageModel
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import TrainingArguments, AutoTokenizer
from trl import SFTTrainer
import os
import json

random_seed = 42
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
BASE_DIR = Path("/scratch/aditya.mishra/lma")
WANDB_PROJECT = "lma_mini_project"
WANDB_RUN_NAME = "vellipomake"

os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_DIR"] = str(BASE_DIR / "wandb")
os.environ["WANDB_CACHE_DIR"] = str(BASE_DIR / "wandb_cache")
os.environ["HF_DATASETS_CACHE"] = str(BASE_DIR / "cache/hf_datasets")
os.environ["HF_METRICS_CACHE"] = str(BASE_DIR / "cache/hf_metrics")

DATASET_DIR = BASE_DIR / "finetuning_datasets" / "combined"
CHECKPOINT_PATH = BASE_DIR / "models" / "deepseek-v3-150m-multilingual" / "final_model"
OUTPUT_DIR = BASE_DIR / "models" / "deepseek-v3-150m-multilingual-lora"
os.makedirs(OUTPUT_DIR, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<pad>"
    print("Tokenizer `pad_token` set to <pad>.")

# Using the DeepSeek Jinja Chat Template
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
tokenizer.chat_template = DEEPSEEK_V3_CHAT_TEMPLATE

model, _ = FastLanguageModel.from_pretrained(
    model_name=str(CHECKPOINT_PATH),
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=False,
)
dataset = load_dataset(
    "json",
    data_files={
        "train": str(DATASET_DIR / "train.jsonl"),
        "validation": str(DATASET_DIR / "validation.jsonl"),
    },
)
print("Dataset loaded.")

def formatting_prompts_func(examples):
    return [
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        for messages in examples["messages"]
    ]

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing=True,
    random_state=random_seed,
)

TOTAL_SAMPLES = 4800
BATCH_SIZE = 4
NUM_EPOCHS = 4
MAX_STEPS = int(NUM_EPOCHS * TOTAL_SAMPLES / BATCH_SIZE)
SAVE_STEPS = int(TOTAL_SAMPLES / BATCH_SIZE)
EVAL_STEPS = int(TOTAL_SAMPLES / (BATCH_SIZE * 2))

print("BATCH_SIZE = ", BATCH_SIZE)
print("MAX_STEPS = ", MAX_STEPS)
print("SAVE_STEPS = ", SAVE_STEPS)
print("EVAL_STEPS = ", EVAL_STEPS)
print()

training_arguments = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,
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

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_arguments,
    # Datasets
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    # Formatting & Efficiency
    formatting_func=formatting_prompts_func,
    max_seq_length=1024,
    packing=True,
    dataset_num_proc=2,
)

trainer.train()
model.save_pretrained(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))
print("Adapters and tokenizer saved.")

# CUDA_VISIBLE_DEVICES=2 nohup python3 model/backpack.py > lora_peft.logs 2>&1 &
