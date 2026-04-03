# Fine-Tuning a Transformer Model for Token Classification (Chunking)

This repository contains the implementation for **Assignment NLP – 5**, completed as part of a Data Science Internship. The objective of this project is to build and fine-tune a transformer model to perform Chunking (Phrase Detection) using token classification techniques.

## 🎯 Objective
To fine-tune a pre-trained transformer model (`DistilBERT`) on a token classification task, handling dataset preprocessing, subword tokenization alignment, model training, evaluation, and custom sentence inference.

## 🛠️ Tools and Technologies
* **Language:** Python
* **Libraries:** Hugging Face `transformers`, `datasets`, `evaluate`, `seqeval`
* **Framework:** PyTorch (`accelerate`)
* **Environment:** Jupyter Notebook / Google Colab

## 📊 Dataset & Model
* **Dataset:** [CoNLL-2003](https://huggingface.co/datasets/eriktks/conll2003) (Parquet conversion branch used for security compatibility).
* **Task Focused:** Chunking (Phrase-level grouping).
* **Base Model:** `distilbert-base-uncased` (Chosen for a balance of high accuracy and faster training times on CPU/standard hardware).

## 🚀 Pipeline Workflow

1. **Data Preprocessing:** 
   * Tokenized the dataset using the DistilBERT fast tokenizer.
   * Addressed the subword tokenization challenge by properly aligning sequence labels.
   * Handled special tokens (`[CLS]`, `[SEP]`, and subword fragments) by assigning them a label of `-100` so they are ignored by the PyTorch CrossEntropyLoss function.
2. **Model Initialization:**
   * Used `AutoModelForTokenClassification` with dynamically mapped `id2label` and `label2id` dictionaries based on the dataset's unique chunk tags.
3. **Training:**
   * Trained for 3 epochs using the Hugging Face `Trainer` API.
4. **Evaluation:**
   * Utilized the `seqeval` metric to accurately calculate Precision, Recall, F1 Score, and Accuracy, ignoring the `-100` padding tokens.

## 📈 Results
After 3 epochs of training on a subset of the CoNLL-2003 dataset, the model achieved the following evaluation metrics:
* **Accuracy:** ~92.7%
* **F1 Score:** ~0.865
* **Precision:** ~0.847
* **Recall:** ~0.885

## 💻 Custom Inference Example
The model successfully groups tokens into grammatical phrases on unseen text. 

**Input:** `"John works at Google in California"`
**Output:**
* `John` → **NP** (Noun Phrase)
* `works` → **VP** (Verb Phrase)
* `at` → **PP** (Prepositional Phrase)
* `Google` → **NP** (Noun Phrase)
* `in` → **PP** (Prepositional Phrase)
* `California` → **NP** (Noun Phrase)

## 📝 Key Learnings & Observations
**POS Tagging vs. Chunking:**
* **POS Tagging (Grammar-level):** Assigns a grammatical category (Noun, Verb, Adjective) to individual words. It focuses on single-token syntax.
* **Chunking (Phrase-level):** A medium-level difficulty task that groups consecutive tokens into grammatical phrases (like Noun Phrases or Verb Phrases). It requires the model to understand the boundaries and relationships between multiple words.

**Challenges:**
The primary challenge was ensuring sequence labels correctly aligned with WordPiece subword tokens. Using `seqeval` instead of standard accuracy was also vital, as standard accuracy is heavily skewed by the dominant "O" (Outside) tags in sequence labeling tasks.

---
*Developed as part of the Data Science Internship Tasks (February 2026).*
