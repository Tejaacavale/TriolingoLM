import json
import os
import re
import unicodedata
from pathlib import Path
from tqdm import tqdm

# For splitting data
from sklearn.model_selection import train_test_split

# NLTK is the standard for English sentence segmentation
# You may need to run this once:
# import nltk
# nltk.download('punkt')
from nltk.tokenize import sent_tokenize

# -------------------------
# Settings
# -------------------------
INPUT_FILE = "/scratch/aditya.mishra/lma/raw/c4_en_1.5B_tokens_subset.jsonl"
OUTPUT_DIR = Path("/scratch/aditya.mishra/lma/processed_english_split")
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.95, 0.025, 0.025
SEED = 42

# -------------------------
# Setup
# -------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output will be saved to: {OUTPUT_DIR}")

def enhanced_clean_text(text: str) -> str:
    """
    Applies robust cleaning rules to the text. This function is language-agnostic.
    """
    if not isinstance(text, str):
        return ""

    # 1. Unicode normalization (handles different quote types, etc.)
    text = unicodedata.normalize('NFKC', text)
    
    # 2. Specific removals (URLs, emails, HTML tags, etc.)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove some special characters but keep sentence-ending punctuation
    text = re.sub(r"[\"#$%&'*+<=>@^_`{|}~]", " ", text)
    
    # 3. Consolidate whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def process_document(doc_text: str) -> str:
    """
    Processes a single document by cleaning and segmenting it for English.
    """
    cleaned_text = enhanced_clean_text(doc_text)
    if not cleaned_text or len(cleaned_text) < 50:
        return None

    # --- KEY CHANGE: Use NLTK for English sentence segmentation ---
    sentences = sent_tokenize(cleaned_text)

    # Filter out very short sentence fragments
    valid_sentences = [s.strip() for s in sentences if len(s.split()) > 3]

    if not valid_sentences:
        return None

    # Re-join sentences to preserve document context
    return " ".join(valid_sentences)

def save_jsonl(data, path):
    """Saves a list of dictionaries to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def main():
    print("--- Starting English Data Processing ---")
    
    processed_documents = []
    
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for line in f)

        with open(INPUT_FILE, "r", encoding="utf-8") as infile:
            pbar = tqdm(total=total_lines, unit="docs", desc="Processing English documents")
            for line in infile:
                try:
                    data = json.loads(line)
                    processed_doc = process_document(data.get("text", ""))
                    if processed_doc:
                        processed_documents.append({"text": processed_doc})
                except json.JSONDecodeError:
                    continue
                finally:
                    pbar.update(1)
            pbar.close()

    except FileNotFoundError:
        print(f"Error: Input file not found at {INPUT_FILE}")
        return

    print(f"\nTotal English documents processed: {len(processed_documents):,}")

    if not processed_documents:
        print("No documents were processed. Exiting.")
        return

    # --- Splitting the DATASET ---
    train_data, temp_data = train_test_split(
        processed_documents, test_size=(1 - TRAIN_RATIO), random_state=SEED
    )
    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_data, test_data = train_test_split(
        temp_data, test_size=relative_test_size, random_state=SEED
    )

    print(f"Train size: {len(train_data):,}")
    print(f"Validation size: {len(val_data):,}")
    print(f"Test size: {len(test_data):,}")

    # --- Saving Files ---
    save_jsonl(train_data, OUTPUT_DIR / "train.jsonl")
    save_jsonl(val_data, OUTPUT_DIR / "validation.jsonl")
    save_jsonl(test_data, OUTPUT_DIR / "test.jsonl")

    print(f"\nEnglish preprocessing complete. Files saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()