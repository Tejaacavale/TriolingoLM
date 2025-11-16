import json
import random
from pathlib import Path

# Configuration
base_dir = Path("/scratch/aditya.mishra/lma")
languages = [base_dir / "processed_english",
             base_dir / "processed_hindi",
             base_dir / "processed_nepali"]
splits = ["train", "validation", "test"]
out_dir = base_dir / "processed_combined"
random_seed = 42  # ensures reproducibility

# Create output folder if not exists
out_dir.mkdir(exist_ok=True)

random.seed(random_seed)

for split in splits:
    all_data = []

    # Load data from all languages
    for lang in languages:
        file_path = lang / f"{split}.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            all_data.extend(lines)

        print(f"Loaded {len(lines):,} lines from {file_path}")

    # Shuffle merged data
    random.shuffle(all_data)

    # Write combined file
    out_file = out_dir / f"{split}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        f.writelines(all_data)

    print(f"Saved {len(all_data):,} lines → {out_file}")

print("\nAll splits combined and shuffled successfully.")
