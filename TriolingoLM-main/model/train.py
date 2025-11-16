import os
import torch
import wandb
from datasets import load_dataset
from transformers import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    LlamaTokenizer,
)
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

BASE_DIR = Path("/scratch/aditya.mishra/lma")
PROCESSED_DATASET_PATH = BASE_DIR / "processed_combined"
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "multilingual_bpe_tokenizer.model"
OUTPUT_DIR = BASE_DIR / "models" / "deepseek-v3-150m-multilingual"
TOKENIZER_DIR = TOKENIZER_PATH.parent

print(f"Ensuring all required directories exists: {BASE_DIR}")
BASE_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATASET_PATH.mkdir(parents=True, exist_ok=True)
TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WANDB_PROJECT = "lma_mini_project"
WANDB_RUN_NAME = "pretraining"
# Calculation for 2 epochs with 4,573,914 samples
MAX_TRAIN_STEPS = 142_945
PER_DEVICE_TRAIN_BATCH_SIZE = 8
PER_DEVICE_EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 3e-4
WARMUP_RATIO = 0.03
SHUFFLE_BUFFER_SIZE = 10000
MODEL_MAX_LENGTH = 1024
SAVE_STEPS = 28_000
LOGGING_STEPS = 50
EVAL_STEPS = 28_000

os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_RUN_NAME"] = WANDB_RUN_NAME
os.environ["WANDB_DIR"] = str(BASE_DIR / "wandb")
os.environ["WANDB_CACHE_DIR"] = str(BASE_DIR / "wandb_cache")
os.environ["HF_DATASETS_CACHE"] = str(BASE_DIR / "cache/hf_datasets")
os.environ["HF_METRICS_CACHE"] = str(BASE_DIR / "cache/hf_metrics")


def main():
    wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME)

    tokenizer = LlamaTokenizer(vocab_file=str(TOKENIZER_PATH))
    tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "right"

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
            return_overflowing_tokens=False,
        )
    train_file = str(PROCESSED_DATASET_PATH / "train.jsonl")
    eval_file = str(PROCESSED_DATASET_PATH / "validation.jsonl")

    raw_train_dataset = load_dataset(
        "json", data_files=train_file, split="train", streaming=True
    )
    raw_eval_dataset = load_dataset(
        "json", data_files=eval_file, split="train", streaming=True
    )

    # Map the tokenization function to the datasets
    tokenized_train_dataset = raw_train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=list(next(iter(raw_train_dataset)).keys()),
    )
    tokenized_eval_dataset = raw_eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=list(next(iter(raw_eval_dataset)).keys()),
    )
    train_dataset = tokenized_train_dataset.shuffle(
        seed=42, buffer_size=SHUFFLE_BUFFER_SIZE
    )
    eval_dataset = tokenized_eval_dataset
    print("Datasets loaded and tokenization map applied.")

    config = DeepseekV3Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=600,
        intermediate_size=1800,
        num_hidden_layers=10,
        num_attention_heads=10,
        num_key_value_heads=10,
        max_position_embeddings=MODEL_MAX_LENGTH,
        first_k_dense_replace=10,
        n_routed_experts=None,
        moe_layer_freq=0,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        pad_token_id=tokenizer.pad_token_id,
        unk_token_id=tokenizer.unk_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    model = DeepseekV3ForCausalLM(config)
    print(
        f"Num params = {sum(p.numel() for p in model.parameters())/1e6:.3f}M parameters."
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        run_name=WANDB_RUN_NAME,
        max_steps=MAX_TRAIN_STEPS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=5,
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        report_to="wandb",
        bf16=torch.cuda.is_bf16_supported(),
        tf32=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    final_model_path = os.path.join(OUTPUT_DIR, "final_model")
    trainer.save_model(final_model_path)
    wandb.finish()

if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=0 nohup python3 model/iterable.py > train.logs 2>&1 &