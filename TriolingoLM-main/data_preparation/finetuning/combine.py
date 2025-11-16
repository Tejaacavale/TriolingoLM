import json
import random
from pathlib import Path
import glob

random.seed(42)
BASE_DIR = Path("/scratch/aditya.mishra/lma/finetuning_datasets")
OUTPUT_DIR = BASE_DIR / "combined"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FILE_TYPES_TO_COMBINE = ["train", "validation", "test"]

def find_dataset_folders(base_path: Path):
    """
    Dynamically finds all dataset subfolders within the base path,
    excluding the output directory itself.
    """
    folders = [d for d in base_path.iterdir() if d.is_dir() and d.name != OUTPUT_DIR.name]
    print(f"Discovered the following dataset folders: {[f.name for f in folders]}")
    return folders

def combine_and_shuffle():
    """
    Finds all dataset folders, reads their respective train, validation, and test files,
    combines them, shuffles the data, and writes the combined output.
    """
    dataset_folders = find_dataset_folders(BASE_DIR)

    for file_type in FILE_TYPES_TO_COMBINE:
        all_samples = []
        if file_type == "test":
            pattern = f"*{file_type}*.jsonl"
        else:
            pattern = f"{file_type}.jsonl"

        for folder in dataset_folders:
            file_paths = glob.glob(str(folder / pattern))
            
            for file_path in file_paths:
                file_path_obj = Path(file_path)
                with open(file_path_obj, "r", encoding="utf-8") as infile:
                    for line in infile:
                        try:
                            sample = json.loads(line.strip())
                            # Tag with the source dataset's folder and file name for clarity
                            sample["source"] = f"{folder.name}/{file_path_obj.name}"
                            all_samples.append(sample)
                        except json.JSONDecodeError:
                            continue
        
        # Shuffle all samples together to mix the datasets
        random.shuffle(all_samples)
        
        # Write the combined shuffled file
        combined_path = OUTPUT_DIR / f"{file_type}.jsonl"
        with open(combined_path, "w", encoding="utf-8") as outfile:
            for sample in all_samples:
                outfile.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"Combined & shuffled {file_type}.jsonl into {combined_path} ({len(all_samples)} samples)")

if __name__ == "__main__":
    combine_and_shuffle()
