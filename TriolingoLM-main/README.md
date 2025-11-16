# TrioLingoLM

This repository contains scripts and notebooks for collecting, preprocessing data, pretraining, finetuning, and evaluating a Small Language Model from scratch. 

## Project Structure

```
.
├── data_preparation/       # Scripts for preparing datasets
│   ├── finetuning/             # Fine-tuning dataset scripts
│   └── pretraining/            # Pretraining dataset scripts
├── evaluation/             # Evaluation scripts and metrics
├── logs/                   # Log files from training and evaluation
├── model/                  # Model training and fine-tuning scripts
├── notebooks/              # Analysis and visualization
├── plots/                  # Loss, perplexity, attention, etc.
├── tokenizer/              # Tokenizer training and validation scripts
├── README.md
└── requirements.txt

```
## Project Resources

- **Datasets:** Available in the [datasets repository](https://huggingface.co/datasets/adityamishraog/lma_mini_project_datasets)
- **Models:** Available in the [models repository](https://huggingface.co/adityamishraog/lma_mini_project_models)


#  Data Collection
## Dataset Creation

The monolingual corpora for English, Hindi, and Nepali were created by sampling subsets from large, high-quality datasets available on the Hugging Face Hub. The size of each subset was determined by a target token count, as measured by the `google/mt5-base` tokenizer. This approach ensures a consistent and standardized measure of data volume across languages.

### 1. English

* **Source**: [C4 (Colossal Clean Crawled Corpus)](https://huggingface.co/datasets/c4)
* **Subset Size**: ~1.5 Billion tokens
* **Description**: The English data is a subset of the C4 dataset, which is derived from a massive web crawl (Common Crawl) and has undergone extensive cleaning to remove boilerplate, code, and offensive language.

### 2. Hindi

* **Source**: [Sangraha (Verified Hindi Split)](https://huggingface.co/datasets/ai4bharat/sangraha)
* **Subset Size**: ~1.2 Billion tokens
* **Description**: I used the verified Hindi (`hin`) portion of the Sangraha dataset from AI4Bharat. Sangraha is a comprehensive collection of datasets for Indian languages, containing high-quality text from various domains, ensuring diversity in the samples. The verified split has been checked by native speakers as human reviewers to ensure quality and correctness

### 3. Nepali

* **Source**: [Nepali-Text-Corpus](https://huggingface.co/datasets/IRIIS-RESEARCH/Nepali-Text-Corpus)
* **Subset Size**: ~300 Million tokens
* **Description**: The Nepali corpus was sourced from the `IRIIS-RESEARCH/Nepali-Text-Corpus`, which aggregates text from multiple sources including news articles and Wikipedia, providing a diverse collection of modern Nepali text.
Based on the code snippets you provided, here is a corrected and more accurate description of your data cleaning process.

### Data Cleaning and Preprocessing
The following cleaning and preprocessing steps were performed:

* **Unicode Normalization**: All text was normalized using `unicodedata.normalize('NFKC')` to handle various unicode representations consistently, including different types of quotes and symbols.
* **Regex-based Noise Removal**: Regular expressions were used to remove a variety of unwanted elements from the text, including:
    * HTML tags (`<.*?>`)
    * URLs and web addresses (`http\S+|www\S+`)
    * Email addresses (`\S+@\S+`)
    * Specific special characters and punctuation (`[\"#$%&'*+,;<=>@^_`{|}~]`)
* **Whitespace Consolidation**: Multiple spaces were replaced with a single space, and leading/trailing whitespace was trimmed to ensure consistent formatting.
* **Sentence Segmentation**: Documents were segmented into individual sentences using language-specific libraries to maintain document context while ensuring proper sentence boundaries:
    * For English documents, the NLTK library's `sent_tokenize` function was used.
    * For Hindi and Nepali documents, the **Indic NLP Library** (`indicnlp.tokenize.sentence_tokenize`) was used.
* **Heuristic Filtering**: Documents were filtered based on length, and sentences shorter than three words were removed to eliminate fragments.

### Dataset Splitting

After preprocessing, the cleaned documents were split into training, validation, and test sets. The `sklearn.model_selection.train_test_split` function was used with a fixed `SEED` of **42** to ensure reproducibility. The final split ratios were:

- Training: 95%
- Validation: 2.5%
- Test: 2.5%


### Data Cleaning
To ensure high-quality data, the following steps were applied:

- **Sentence Segmentation** for all documents  
- **Language Detection using langdetect**
- **Regex-based noise removal** (HTML tags, special symbols, malformed Unicode, etc.)  
- **Heuristic approaches**:
  - Filtering by sentence length  
  - Removing boilerplate text (e.g., headers, footers, navigation)  
  - Language identification for correctness  

**Note:** 
- Manual checking of datasets was performed to ensure that the data is of high quality despite insufficient claims by multiple dataset curators about the superior quality of their data. 
- For instance, c4-Hindi corpus had significant Chinese, Tamizh and irrelevant text in it. Cleaning it up and using it would significantly reduce the number of training tokens and overcomplicate data processing.
- Hence, I switched datasets multiple times to ensure good quality easy to process data is used.

# Dataset Statistics
## English
- Sampled Characters per Token (CPT): 3.89  
- Known Total Tokens: 1,500,000,000  
- Estimated Total Characters: 5,839,321,198  

## Hindi
- Sampled Characters per Token (CPT): 2.49  
- Known Total Tokens: 1,200,000,000  
- Estimated Total Characters: 2,988,898,462  

## Nepali
- Sampled Characters per Token (CPT): 2.57  
- Known Total Tokens: 300,000,000  
- Estimated Total Characters: 771,663,064  

# Tokenization
A **SentencePiece** tokenizer was implemented because it is language-independent and does not rely on whitespace-based tokenization, making it well-suited for handling diverse scripts such as Latin (English) and Devanagari (Hindi, Assamese). Unlike traditional BPE approaches that often bias toward high-resource languages, SentencePiece allows training a shared subword vocabulary directly from raw text, ensuring better representation of under-resourced languages and more consistent tokenization across multilingual data.

## On the usage of utf-8 instead of ascii
The key feature of UTF-8 is that it's a variable-width encoding. This means it uses a different number of bytes to store different characters, making it highly efficient:

- 1 Byte: For all basic English characters (the ones in ASCII).
- 2 Bytes: For characters from Latin-based European languages (e.g., é, ü).
- 3 Bytes: For most other common characters, including the Devanagari script used for Hindi and Nepali. The character 'क' is stored as 3 bytes in UTF-8.
- 4 Bytes: For rarer characters and emojis.

ASCII contains only 128 characters for English letters (A-Z, a-z), numbers (0-9), and basic punctuation. On the other hand, UTF-8 is a universal standard designed to represent every character from every language. It can represent over 149,000 characters from the Unicode standard, including scripts like Devanagari, Cyrillic, and emojis.

With ensure_ascii=False: one can write the actual 'क' character to the file. This creates a human-readable file and is the standard practice for multilingual data. This is why it must be paired with encoding="utf-8" when I open the file.

## Why SentencePiece is Preferred Over Other Tokenizers
SentencePiece is a widely used library for training subword tokenizers, favored for its unique advantages over traditional tokenization methods.

* **Language Agnostic:** It operates directly on raw text without relying on whitespace, which is crucial for languages like Hindi and Nepali that have complex morphology and don't always use simple space-based word separation. This allows a single model to work across diverse languages.
* **Subword Tokenization:** It effectively handles out-of-vocabulary (OOV) words by breaking them down into meaningful subword units, improving a model's ability to generalize.
* **Raw Text Input:** It trains directly on raw text, eliminating the need for pre-processing or prior tokenization, simplifying the data pipeline.

## The Tokenization Algorithm Spectrum

The choice between different tokenization algorithms represents a trade-off between efficiency for general text generation and fidelity for structured, downstream tasks. These algorithms fall on a spectrum:

* **Unigram:** At one end, this probabilistic model is **best for multilingual generation**. It produces the most efficient and semantically meaningful subword units for morphologically rich languages like Hindi and Nepali.
* **BPE:** This algorithm sits in the middle, offering a **good balance** between the two extremes.
* **Byte-level BPE:** At the other end, this method is **best for structured finetuning tasks** due to its guaranteed character-level fidelity, but it's highly inefficient for natural language.

The spectrum exists because of the fundamental approach of each algorithm. **Unigram's** focus on statistical efficiency for natural language can sometimes lead to multi-digit numbers being treated as a single token, which is a drawback for tasks requiring precise digit manipulation. Conversely, **Byte-level BPE** guarantees every character is a token, making it perfect for structured data like dates and code but also leading to very long and computationally expensive sequences for natural language.

For a balance that offers reasonable performance on both general text generation and structured tasks, **BPE** is selected as a compromise.

## Tokenizer Performance On Validation Set

### Raw Statistics
* Total Documents Processed: 120,367
* Total Tokens Generated: 55,190,233
* Total Unknown ('<unk>') Tokens: 79,975
* Average Tokens per Document: 458.52
* Percentage of Unknowns: 0.1449%
* Average Compression Ratio: 0.2204 (tokens per character)
* Standard Deviation of Ratio: 0.0278

### Interpretation & Verdict

* The unknown token percentage of **0.1449%** is a very strong result. It shows the vocabulary is comprehensive and can handle unseen data effectively. Out of every 10,000 tokens from the validation set, only about 14 were unknown.

* The compression ratio of **0.2204** is excellent. This means a 100-character string is represented by just 22 tokens on average. This high efficiency is crucial for fitting more context into the model's input limit.

* The extremely low standard deviation of **0.0278** is a fantastic sign for a multilingual tokenizer. It indicates that the tokenizer's high efficiency is stable and consistent across the different languages (English, Hindi, Nepali) in the data.

## Choice of LlamaTokenizer as Wrapper Over Alternatives

- It's a quick and straightforward way to get the tokenizer working with the Hugging Face Trainer. 

- It does not require manual creation and configuration using a tokenizer_config.json file, LlamaTokenizer can be initialized directly with just the .model file. 

- LlamaTokenizer is inherently designed to handle SentencePiece models. It's a PreTrainedTokenizerFast under the hood and understands the SentencePiece model format, making it a reliable wrapper without needing to build a custom class from scratch.

- Directly using sentencepiece.SentencePieceProcessor is powerful but incompatible with the Hugging Face Trainer's API out of the box. I'd have to write a custom wrapper class to translate the sentencepiece methods into the expected transformers methods, which is better to avoid.

- T5Tokenizer was another alternative but unlike LLaMA, which uses both bos and eos for generation, T5 models are often trained without an explicit bos token. Instead, T5's decoder starts with the pad_token_id. This fundamental difference in how they handle sequence boundaries makes the T5Tokenizer a poor choice for a model trained with both bos and eos tokens.

## Retraining tokenizer with character_coverage increased to 99.995% from 99.95%
- Reconstruction accuracy increased from 86.60% to 98.36%.  
- Perfectly reconstructed samples increased by 14,156.  
- Total `<unk>` tokens reduced from 79,975 to 10,322.  
- Unknown token percentage dropped from 0.145% to 0.019%.  
- Average tokens per sample and compression ratio remained effectively unchanged.  
- Relatively rare and special characters are now correctly tokenized.  
- A higher character coverage is very often used when training tokenizers on multilingual data to be able to handle the diversity in scripts.


| Metric | 99.95% Coverage | 99.995% Coverage | Improvement / Notes |
|--------|----------------|-----------------|-------------------|
| Perfectly Reconstructed Samples | 104,233 / 120,367 | 118,389 / 120,367 | +14,156 samples |
| Reconstruction Accuracy | 86.5960% | 98.3567% | +11.76% |
| Total `<unk>` Tokens | 79,975 | 10,322 | Drastic reduction |
| Unknown Tokens (%) | 0.1449% | 0.0187% | Significant drop |
| Total Tokens Generated | 55,190,233 | 55,277,408 | Slight increase |
| Avg. Tokens per Sample | 458.52 | 459.24 | Minimal change |
| Avg. Compression Ratio | 0.2204 | 0.2207 | Essentially unchanged |

# Static Setup Decisions
We decide upon the following, and then run variations for other variables in the entire experimental setup
## Model Hyperparameters

- Optimization task: Given a certain parameter quota, how to allocate to hidden size, number of attention heads, depth of the SLM, etc.
- Insights from the paper: [The Impact of Depth on Compositional Generalization in
Transformer Language Models](https://arxiv.org/pdf/2310.19956).
- For a 134M size model, the paper suggests keeping the ratio d_ff/d_model between 2 and 4. Hence, it was set to 3.
- For a 134M parameter model, performance is similar for 8-12 layers, but more than that lead to performance deterioration. Hence, it was set to 10.
- Then, the number of attention heads and hidden size were adjusted to meet the parameter quota. 
  - attn heads = 10
  - hidden_size = 600
- Hence, final parameter count = 133.7M (133,785,880).

## Use of LoRA over FFT
- LoRA drastically reduces VRAM and storage needs. It trains faster, especially when used with specialized libraries like Unsloth (known for taking very little VRAM) and saves small, portable adapter files instead of full model copies which are a 1000 times bigger.
- Prevents Catastrophic Forgetting by keeping the core model frozen without overwriting the model's general pre-trained knowledge. Full fine-tuning on narrow tasks risks degrading the model's overall language fluency.
- The tasks are simple, syntactic rule-learning. They only require a small change to the model's weights. Full fine-tuning is a massive overkill for this level of adaptation.

# Pretraining
- **Weights initialization**:
  - Linear and convolutional weights: He/Kaiming initialization, scaled to input size to make input variance = output variance for each layer thus preventing gradients from vanishing and exploding.  
  - Biases in linear and convolutional layers = 0.  
  - Embedding weights: truncated normal distribution; no biases.  
  - Normalization layers: scale set to one, shift set to zero.  
  - RNN weights are scaled normal distribution to prevent exploding gradients with zero biases.  

- **Training setup**  
  - The model pretrained for **1 epoch** on the training corpus amounting to a total of **142,945 steps**.  
  - Validation performed roughly every **28k steps** (5 evaluations in total).  
  - Validation loss decreased consistently across runs, with no signs of overfitting.  

- **Gradient behavior**  
  - Gradient norm dropped quickly in the early phase and stabilized around **0.4**.  
  - Since values stayed well above **0.1**, the model was still actively learning.  
  - No sudden spikes were observed, which indicates stable training.  

- **Learning rate schedule**  
  - Used a **cosine learning rate schedule**. (Standard practice)
  - Starts high and smoothly decays following a cosine curve.  
  - This allows the model to make large updates at the start, then gradually settle into fine adjustments toward the end of training.  

- **Plots from training** (Plots taken from W&B history) 
  - <img src="./plots/grad_norm_plot.png" alt="Gradient Norm Plot" width="500"/>  
  - <img src="./plots/loss_plot.png" alt="Loss Plot" width="500"/>  
  - <img src="./plots/eval_loss_plot.png" alt="Eval Loss Plot from W&B" width="500"/>  
  - <img src="./plots/perplexity_plot.png" alt="Perplexity Plot" width="500"/>  

# Performance of Pretrained Model
- Overall Generation: Loss = 3.46, Perplexity = 31.95  
  - English: Loss = 3.6601, Perplexity = 38.8651  
  - Hindi: Loss = 3.1735, Perplexity = 23.8906  
  - Nepali: Loss = 3.2373, Perplexity = 25.4651  
- Task 1 (String Concatenation, Random): Loss = 5.56, Perplexity = 260.06, Accuracy = 0.00%  
- Task 1 (String Concatenation, Coherent): Loss = 6.14, Perplexity = 463.35, Accuracy = 0.00%  
- Task 2 (Date Format Change): Loss = 5.11, Perplexity = 165.03, Accuracy = 0.00%  
- Tasks 1 & 2 Combined: Loss = 5.54, Perplexity = 255.12, Accuracy = 0.00%

## Interpreting the Perplexity Results
1. English Data Quality:
    - The English C4 corpus, despite cleaning, retained more noise (boilerplate, web artifacts, inconsistent formatting).
    - The Hindi and Nepali datasets were comparatively cleaner and domain-consistent as they were human-verified.
    - Hence, the model could learn reliable statistical patterns better in Hindi and Nepali.
2. Script-based Efficiency
    - With only 26 base characters, BPE often fragments English words into multiple subwords (e.g., res, pons, ibility), lengthening sequences and making semantic reconstruction harder.
    - Devanagari offers a larger inventory (consonants, vowels, matras, conjuncts, diacritics), allowing BPE to encode more linguistic information per token than English.
    - This leads to denser, more efficient tokenization, while English faces a structural bottleneck despite 50% data share.
    - Note that both Hindi and Nepali have almost the same script, so a carryover effect may have been involved.

# Synthetic Dataset Generation for Finetuning
## String Concatenation
<img src="./data_preparation/finetuning/string_concatenation/devanagari_pfsa.png" alt="PFSA Diagram" width="600" />

- Both random strings as well as coherent words (from the list of 1000 most common English words) are included to analyze performance separately.
- character-level probabilistic finite state automata (PFSA) used for generating random words in devanagri to mimic real word style.
- capture syntactic structure of the languages but nothing semantic
- this is because rule-based task should not be biased towards just words with semantic significance
- Multiple prompt phrasings used for better generalizability and task understanding and to prevent memorization:
    1. Concatenate these two strings: '{}' and '{}'.
    2. Join the following strings together: '{}', '{}'.
    3. Please combine '{}' and '{}'.

## Date Format Change
- Dates randomly sampled from 1st Jan 1950 to 31st Dec 2050
- Leap years, month/year boundaries, etc taken into account
- Multiple prompt phrasings used for better generalizability and task understanding and to prevent memorization:
    1. Change the date {date} (formatted as YYYY-MM-DD) to DD/MM/YYYY format.
    2. Given the date {date} in YYYY-MM-DD, what is the equivalent in DD/MM/YYYY format?
    3. Please reformat the date {date} from YYYY-MM-DD to DD/MM/YYYY.
    Take this date, {date} (YYYY-MM-DD), and output it as DD/MM/YYYY.

# Variations in Experiments
## Inclusion of System Prompt
- Experimented with using one generic system prompt ("You are a helpful assistant...") for both tasks.
  - The main reason was to promote generalization and train a single, versatile agent.
  - Forces the model to understand the specific task from the user's prompt, and not the system prompt.

## Choice of LoRA Parameters
- Took very standard choice of hyperparams for LoRA as suggested on [Unsloth Lora Hyperparameters Documentation](https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide).
- Selected r=16 as the tasks are relatively simple rule-based tasks.

## Chat Templates
Experimented with two types of chat templates:

- Role-based format which uses explicit roles: `System:`, `User:`, `Assistant:`
- Simplified QA format which uses lightweight markers: `<q>`, `<a>`. Later experiments explored this simpler variation.

### Loss Computation Approaches:

- In the full-text variation, loss is computed on all the tokens. This is often used to adapt overall style and knowledge.  
- In the instruction-based variation, loss is computed only on the output/answer tokens, with the input/question masked.
- Both approaches were applied to the syntactic tasks (A+B → AB, YYYY-MM-DD → DD/MM/YYYY) to compare performance. 
 

## Evaluation 
1. Loss and perplexity are measured on the test set from the pretraining corpus.
2. Accuracy, Loss and Perplexity evaluated on the finetuning tasks.


# Iterations Run

## First Iteration:
**Role-Based Prompts + Joint Finetuning on Both Tasks + Loss Computatoin on Entire Sequence**

* Used role-based prompt format (`System:`, `User:`, `Assistant:`).
* Finetuned the same model for both tasks simultaneously.
* Observation:
  - Very few correct outputs for string concatenation; date format change was consistently poor.
  - Many outputs repeated the input prompts instead of answering.
* **Insights:** 
  - The role-based template may have been too complex for a small model and simple tasks. 
  - Loss was being computed on the entire sequence, not just the answer. Maybe this led to the repition of the input prompts in the outputs.


## Second Iteration:

**Switched to QA format + computed loss only on completions (answers) by masking out the question tokens**
* This setup clarified the hardest logic-rule part of the task for the model.
* Inspected tokenization to understand how the tokens were being processed.
    - Found that the question answer tags were being split into three separate subword tokens.
    - To address this, increased the vocabulary size by 4: `<q>`, `</q>`, `<a>` and `</a>` by adding special tokens.

* Observations:
  - Training loss converged higher, showing how the model was now forced to do next token prediction for the hardest part of the task, and not the entire sentences which invloved framing the questions in regular English.
  - Model stopped repeating the input prompts. Hence, the change in loss computation improved model behaviour.
* String concatenation performance (especially with English words) improved.
* Date format task remained poor, suggesting the model may not handle both tasks together well due to small size and limited capacity.

## Third Iteration: 
**Separate LoRA Adapters + Doubled Dataset sizes + Simplified Prompts**

* Trained separate LoRA adapters for each task instead of combining them.
* Doubled the dataset size for both tasks to strengthen supervision.
* Simplified prompts for more direct instruction.
* Removed single quotes from string concatenation examples to make token extraction easier.

<img src="plots/lora_train_loss.png" width="500">

<img src="plots/lora_eval_loss.png" width="500">

<img src="plots/lora_grad_norm.png" width="500">

**Plot Observations:**
- The train loss for lora_role_based (yellow) converges significantly lower showing that the model was learning the not so useful patterns when loss was being computed on the entire sequnce.
- Early stopping was used.
- Grad norm fluctuations: 
  1. Early training steps show very high gradient fluctuations for task-specific LoRAs (green/red), indicating the model is exploring weight space to learn the logic rules.
  2. Date-format LoRA (green) stabilizes around a low gradient norm (~0.1–0.2), suggesting the model has nearly plateaued in learning this task.
  3. String concatenation LoRA (red) shows rising gradients toward the later steps (~0.8–1.0), indicating the model still struggles and does not converge properly due to insufficient capacity.
  4. Role-based LoRA (yellow) maintains a steady low gradient norm (~0.1–0.2), which reflects easier convergence on general patterns as loss was computed on the entire sequence for that run. 


# Final Evaluation and Analysis
| Metric                                      | Pretrained Model                         | Finetuned Model              |
| ------------------------------------------- | ---------------------------------------- | ---------------------------- |
| **Generation**                              | Loss: 3.46<br>Perp: 31.95                | Loss: 3.53<br>Perp: 34.63      |
| **Task 1: String Concatenation (Random)**   | Loss: 5.56<br>Perp: 260.06<br>Acc: 0.00% | Loss: 5.62<br>Perp: 277.19<br>Acc: 0.00% |
| **Task 1: String Concatenation (Coherent)** | Loss: 6.14<br>Perp: 463.35<br>Acc: 0.00% | Loss: 5.92<br>Perp: 489.44<br>Acc: 0.00%  |
| **Task 2: Date Format Change**              | Loss: 5.11<br>Perp: 165.03<br>Acc: 0.00% | Loss: 4.99<br>Perp: 147.87<br>Acc: 0.00% |
| **Tasks 1 & 2: Combined**                   | Loss: 5.54<br>Perp: 255.12<br>Acc: 0.00% | Loss: 5.57<br>Perp: 264.76<br>Acc: 0.00% |

Note that the model is, on average, slightly less surprised at these new samples, as shown by the perplexity values. However, it can not make valid predictions for any of the tasks, or any configurations of the tasks.
Possible reasons behind poor performance at these tasks:

## (1) Limited Model Capacity and Architecture
- Transformers’ capacity to copy or recall arbitrary input grows exponentially with the number of heads.  
- Tiny models can only reliably copy very short sequences or simple patterns due to lack of depth, width and attention heads.  
- Empirical studies show that small models struggle with multi-step algorithmic compositions and often require retraining for each sub-task.  

## (2) Attention and Memory Bottlenecks
- Rule-based tasks often require tracking specific tokens across positions, which relies on self-attention.  
- Out-of-distribution tests show that even large LMs fail string-reversal and arithmetic tasks when attention on necessary tokens weakens. [Attend or Perish: Benchmarking Attention in Algorithmic Reasoning](https://arxiv.org/html/2503.01909v2)  
- Small models are more prone to mixing up distant characters without recurrent memory or internal gating.  
- This leads to errors in rule-based transformations, such as reversed strings or aligned token sequences.

## (3) Subword Tokenization Bottlenecks
- Tokenization breaks the one-to-one link between characters and tokens.  
- Editing or inserting letters (e.g., “hallo” → “hello”) requires splitting or merging rarely-seen token combinations.  
- Natural text rarely reports its own characters explicitly, so models receive minimal signal for character-level reasoning.  
- Small models lack the granularity to perform fine-grained string manipulations reliably.  
  **Note:** I also manually checked if all the single characters were present as tokens in the tokenizer's vocab. All the lowercase and uppercase English characters did exist, however the likelihood of the next prediction being a token corresponding to a single character is almost always next to 0.

## (4) Other Failure Cases
- Many synthetic character-level tasks reveal that small LMs struggle to count letters or perform basic edits (e.g. the famous Strawberry Problem).  


# Idea: Single-Character Token Prediction Hypothesis

One potential idea I had was to always select the token with the highest probability that corresponds to a single character.  

- This approach would ensure that the model operates at the true character level, potentially solving issues caused by subword tokenization.  
- However, implementing this “hard” selection introduces the issue that backpropagation cannot pass through a non-differentiable argmax choice.  
- As a result, standard fine-tuning pipelines in popular libraries will become infeasible.  
- Any attempt to train under this approach would require complicated workarounds, such as RL methods or specialized gradient estimators, adding significant engineering overhead.
