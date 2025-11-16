import json
import random
import string
from pathlib import Path

# Config
random.seed(42)
TOTAL_SAMPLES = 3_000
BASE_DIR = Path("/scratch/aditya.mishra/lma")
OUTPUT_DIR = BASE_DIR / "finetuning_datasets" / "string_concatenation"
WORD_LIST_FILE = Path("/home/aditya.mishra/lma/mini-project-slm-AdityaMishra3435/data_preparation/finetuning/string_concatenation/english1000.txt")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SYSTEM_PROMPT = "You are a helpful assistant that follows instructions precisely."
ENGLISH_PROMPTS = [
    "Concatenate these two strings: '{}' and '{}'.",
    "Join the following strings together: '{}', '{}'.",
    "Please combine '{}' and '{}'."
]
DEVANAGARI_CLASSIFICATION = {
    "VOWELS": [chr(i) for i in range(0x0905, 0x0915)],
    "CONSONANTS": [chr(i) for i in range(0x0915, 0x093A)],
    "VOWEL_SIGNS": [chr(i) for i in range(0x093E, 0x094D)],
    "VIRAMA": [chr(0x094D)],
    "DIACRITICS": [chr(i) for i in range(0x0901, 0x0904)]
}
LANG_CONFIG = {
    "english": {
        "percentage": 0.50,
        "type": "latin",
        "chars": string.ascii_letters,
        "prompts": ENGLISH_PROMPTS
    },
    "hindi": {
        "percentage": 0.40,
        "type": "devanagari",
        "prompts": ENGLISH_PROMPTS
    },
    "nepali": {
        "percentage": 0.10,
        "type": "devanagari",
        "prompts": ENGLISH_PROMPTS
    }
}

def generate_devanagari_string(length):
    """Builds a structurally valid Devanagari string using a state machine."""
    chars = DEVANAGARI_CLASSIFICATION
    string_so_far = []
    current_state = "START"

    for _ in range(length):
        if current_state == "START":
            char_type = random.choice(["CONSONANTS", "VOWELS"])
            char = random.choice(chars[char_type])
            string_so_far.append(char)
            current_state = "CONSONANT_ADDED" if char_type == "CONSONANTS" else "VOWEL_ADDED"

        elif current_state == "CONSONANT_ADDED":
            next_move = random.choices(
                ["VOWEL_SIGN", "VIRAMA", "NEW_SYLLABLE", "DIACRITIC"], 
                weights=[0.7, 0.1, 0.15, 0.05]
            )[0]

            if next_move == "VOWEL_SIGN":
                char = random.choice(chars["VOWEL_SIGNS"])
                string_so_far.append(char)
                current_state = "VOWEL_SIGN_ADDED"
            elif next_move == "VIRAMA":
                char = chars["VIRAMA"][0]
                string_so_far.append(char)
                current_state = "VIRAMA_ADDED"
            elif next_move == "DIACRITIC":
                char = random.choice(chars["DIACRITICS"])
                string_so_far.append(char)
            else: # NEW_SYLLABLE
                char_type = random.choice(["CONSONANTS", "VOWELS"])
                char = random.choice(chars[char_type])
                string_so_far.append(char)
                current_state = "CONSONANT_ADDED" if char_type == "CONSONANTS" else "VOWEL_ADDED"
        
        elif current_state == "VOWEL_ADDED":
            next_move = random.choices(["NEW_SYLLABLE", "DIACRITIC"], weights=[0.9, 0.1])[0]
            if next_move == "DIACRITIC":
                char = random.choice(chars["DIACRITICS"])
                string_so_far.append(char)
            else:
                char_type = random.choice(["CONSONANTS", "VOWELS"])
                char = random.choice(chars[char_type])
                string_so_far.append(char)
                current_state = "CONSONANT_ADDED" if char_type == "CONSONANTS" else "VOWEL_ADDED"
        
        elif current_state == "VIRAMA_ADDED":
            char = random.choice(chars["CONSONANTS"])
            string_so_far.append(char)
            current_state = "CONSONANT_ADDED"

        elif current_state == "VOWEL_SIGN_ADDED":
            next_move = random.choices(["NEW_SYLLABLE", "DIACRITIC"], weights=[0.9, 0.1])[0]
            if next_move == "DIACRITIC":
                char = random.choice(chars["DIACRITICS"])
                string_so_far.append(char)
            else:
                char_type = random.choice(["CONSONANTS", "VOWELS"])
                char = random.choice(chars[char_type])
                string_so_far.append(char)
                current_state = "CONSONANT_ADDED" if char_type == "CONSONANTS" else "VOWEL_ADDED"
    
    if string_so_far and string_so_far[-1] == chars["VIRAMA"][0]:
        string_so_far.pop()

    return "".join(string_so_far)

def generate_random_string_examples(num_samples, config):
    """Generates a list of examples using appropriate logic for each script."""
    examples = []
    
    for _ in range(num_samples):
        len1 = random.randint(2, 10)
        len2 = random.randint(2, 10)
        
        str1, str2 = "", ""

        if config["type"] == "devanagari":
            str1 = generate_devanagari_string(len1)
            str2 = generate_devanagari_string(len2)
        else: # For English
            str1 = "".join(random.choices(config["chars"], k=len1))
            str2 = "".join(random.choices(config["chars"], k=len2))

        prompt = random.choice(config["prompts"]).format(str1, str2)
        completion = str1 + str2
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion}
            ]
        })
    return examples

def load_word_list(filename):
    """Loads a list of words from a text file, one word per line."""
    try:
        with open(filename, "r", encoding="utf-8") as f:
            words = [line.strip() for line in f.readlines()]
            if not words:
                print(f"Warning: Word file '{filename}' is empty.")
                return []
            print(f"Successfully loaded {len(words)} words from '{filename}'.")
            return words
    except FileNotFoundError:
        print(f"Error: Word file not found at '{filename}'. Please create it.")
        exit(1)

def generate_coherent_word_examples(num_samples, word_list, prompts):
    """Generates examples by combining words from a list."""
    if not word_list: return []
    examples = []
    for _ in range(num_samples):
        word1, word2 = random.sample(word_list, 2)
        prompt = random.choice(prompts).format(word1, word2)
        completion = word1 + word2
        
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion}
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
    """Main function to generate and split the dataset."""
    
    top_1000_english_words = load_word_list(str(WORD_LIST_FILE))

    all_random_examples = []
    for lang, config in LANG_CONFIG.items():
        num_samples = int(TOTAL_SAMPLES * config["percentage"])
        print(f"Generating {num_samples} samples for {lang}:")
        examples = generate_random_string_examples(
            num_samples=num_samples,
            config=config,
        )
        all_random_examples.extend(examples)
        
    random.shuffle(all_random_examples)
    train_split_index = int(TOTAL_SAMPLES * 0.8)
    val_split_index = int(TOTAL_SAMPLES * 0.9)
    train_data = all_random_examples[:train_split_index]
    validation_data = all_random_examples[train_split_index:val_split_index]
    test_random_data = all_random_examples[val_split_index:]

    print("Coherent word samples for English test set: ")
    test_coherent_data = generate_coherent_word_examples(
        num_samples=len(test_random_data),
        word_list=top_1000_english_words,
        prompts=LANG_CONFIG["english"]["prompts"]
    )

    save_to_jsonl(train_data, OUTPUT_DIR / "train.jsonl")
    save_to_jsonl(validation_data, OUTPUT_DIR / "validation.jsonl")
    save_to_jsonl(test_random_data, OUTPUT_DIR / "test_random.jsonl")
    save_to_jsonl(test_coherent_data, OUTPUT_DIR / "test_coherent.jsonl")
    print("Dataset generation complete")

if __name__ == "__main__":
    main()