import json
import random
from pathlib import Path
from datetime import date, timedelta

# Configuration
random.seed(42)
TOTAL_SAMPLES = 6_000
BASE_DIR = Path("/scratch/aditya.mishra/lma")
# New directory for the qa format dataset
OUTPUT_DIR = BASE_DIR / "finetuning_datasets" / "date_format_change_qa"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
USER_PROMPTS = [
    "Change {date} to DD/MM/YYYY",
    "Format {date} as DD/MM/YYYY",
    "Convert {date} to DD/MM/YYYY",
]

def generate_date_examples(num_samples):
    """Generates a list of examples for the date formatting task in <q><a> format."""
    examples = []
    start_date = date(1950, 1, 1)
    end_date = date(2050, 12, 31)
    total_days = (end_date - start_date).days

    print(f"Generating {num_samples} random date examples...")
    for _ in range(num_samples):
        # Generate a random date
        random_days = random.randint(0, total_days)
        random_date = start_date + timedelta(days=random_days)
        input_date_str = random_date.strftime("%Y-%m-%d")
        output_date_str = random_date.strftime("%d/%m/%Y")

        prompt_template = random.choice(USER_PROMPTS)
        user_prompt = prompt_template.format(date=input_date_str)
        formatted_string = f"<q>{user_prompt}</q><a>{output_date_str}</a>"
        examples.append(formatted_string)
        
    return examples

def save_to_txt(data, file_path):
    """Saves a list of strings to a text file."""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(item + "\n")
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

    save_to_txt(train_data, OUTPUT_DIR / "train.txt")
    save_to_txt(validation_data, OUTPUT_DIR / "validation.txt")
    save_to_txt(test_data, OUTPUT_DIR / "test.txt")
    
    print("Date formatting dataset generation complete")

if __name__ == "__main__":
    main()