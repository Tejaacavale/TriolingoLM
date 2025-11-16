import json
import random
from pathlib import Path
from datetime import date, timedelta

# Config
random.seed(42)
TOTAL_SAMPLES = 3_000
BASE_DIR = Path("/scratch/aditya.mishra/lma")
OUTPUT_DIR = BASE_DIR / "finetuning_datasets" / "date_format_change"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SYSTEM_PROMPT = "You are a helpful assistant that follows instructions precisely."
USER_PROMPTS = [
    "Change the date {date} (formatted as YYYY-MM-DD) to DD/MM/YYYY format.",
    "Given the date {date} in YYYY-MM-DD, what is the equivalent in DD/MM/YYYY format?",
    "Please reformat the date {date} from YYYY-MM-DD to DD/MM/YYYY.",
    "Take this date, {date} (YYYY-MM-DD), and output it as DD/MM/YYYY."
]

def generate_date_examples(num_samples):
    """Generates a list of examples for the date formatting task."""
    examples = []
    start_date = date(1950, 1, 1)
    end_date = date(2050, 12, 31)
    total_days = (end_date - start_date).days

    print(f"Generating {num_samples} random date examples...")
    for _ in range(num_samples):
        # 1. Generate a random date
        random_days = random.randint(0, total_days)
        random_date = start_date + timedelta(days=random_days)
        input_date_str = random_date.strftime("%Y-%m-%d")
        output_date_str = random_date.strftime("%d/%m/%Y")

        prompt_template = random.choice(USER_PROMPTS)
        user_prompt = prompt_template.format(date=input_date_str)
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": output_date_str}
            ]
        })
    return examples

def save_to_jsonl(data, file_path):
    """Saves a list of dictionaries to a JSONL file."""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} samples to {file_path}")

def main():
    """Main function to generate, split, and save the dataset."""
    all_examples = generate_date_examples(TOTAL_SAMPLES)
    random.shuffle(all_examples)
    
    # Using 80/10/10 split
    train_split_index = int(TOTAL_SAMPLES * 0.80)
    val_split_index = int(TOTAL_SAMPLES * 0.90)
    
    train_data = all_examples[:train_split_index]
    validation_data = all_examples[train_split_index:val_split_index]
    test_data = all_examples[val_split_index:]

    save_to_jsonl(train_data, OUTPUT_DIR / "train.jsonl")
    save_to_jsonl(validation_data, OUTPUT_DIR / "validation.jsonl")
    save_to_jsonl(test_data, OUTPUT_DIR / "test.jsonl")
    print("Date formatting dataset generation complete")

if __name__ == "__main__":
    main()