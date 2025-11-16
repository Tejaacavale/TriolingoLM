import random
from pathlib import Path
import glob

random.seed(42)

BASE_DIR = Path("/scratch/aditya.mishra/lma/finetuning_datasets")
OUTPUT_DIR = BASE_DIR / "combined_qa"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FILE_TYPES_TO_COMBINE = ["train", "validation", "test"]

def find_qa_dataset_folders(base_path: Path):
    """
    Dynamically finds all dataset subfolders that end with '_qa'.
    """
    # Only find folders ending with '_qa'
    folders = [d for d in base_path.iterdir() if d.is_dir() and d.name.endswith("_qa")]
    print(f"Discovered the following QA dataset folders: {[f.name for f in folders]}")
    return folders

def combine_and_shuffle():
    """
    Finds all QA dataset folders, reads their respective .txt files,
    combines them, shuffles the data, and writes the combined output.
    """
    dataset_folders = find_qa_dataset_folders(BASE_DIR)

    for file_type in FILE_TYPES_TO_COMBINE:
        all_samples = []
        if file_type == "test":
            # pattern to find 'test.txt', 'test_random.txt', etc.
            pattern = f"*{file_type}*.txt"
        else:
            pattern = f"{file_type}.txt"

        for folder in dataset_folders:
            file_paths = glob.glob(str(folder / pattern))
            
            for file_path in file_paths:
                with open(file_path, "r", encoding="utf-8") as infile:
                    for line in infile:
                        sample = line.strip()
                        if sample:
                            all_samples.append(sample)
        
        random.shuffle(all_samples)
        
        combined_path = OUTPUT_DIR / f"{file_type}.txt"
        with open(combined_path, "w", encoding="utf-8") as outfile:
            for sample in all_samples:
                outfile.write(sample + "\n")
        
        print(f"Combined & shuffled {file_type} files into {combined_path} ({len(all_samples)} samples)")

if __name__ == "__main__":
    combine_and_shuffle()