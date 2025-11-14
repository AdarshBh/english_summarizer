---
title: English News Summarizer 🇮🇳
emoji: 📰
colorFrom: pink
colorTo: yellow
sdk: gradio
sdk_version: "4.28.1"
app_file: app.py
pinned: false
---


# English Text Summarization using FLAN-T5

This repository contains a complete implementation of an English text summarizer fine-tuned on the ILSUM 2024 dataset using the FLAN-T5 model. The project was developed in a Kaggle environment and uses HuggingFace Transformers, Datasets, and the Evaluate library for training and evaluation.

## 1. Project Overview

The goal of this project is to build a model that can generate concise summaries of English articles. FLAN-T5 was selected because it performs well on instruction-based tasks and requires less compute compared to larger encoder-decoder models.

The notebook includes the following steps:
- Dataset loading and exploration
- Text cleaning
- Tokenization
- Preprocessing with natural language instructions
- Training using Seq2SeqTrainer
- ROUGE-based evaluation
- Summary generation with a custom inference function

## 2. Dataset

The dataset used is the English portion of the ILSUM 2024 benchmark.
It contains:
- Article: the input passage
- Summary: the corresponding human-written summary

Both the training and validation splits were used. Very short samples and noisy data were removed during preprocessing.

## 3. Model Description

The model used for finetuning:

```
google/flan-t5-base
```

FLAN-T5 is an instruction-tuned version of T5.
Articles were prefixed with an instruction prompt:

```
Summarize the following article:
```

This helps the model follow the summarization task more accurately.
The model was trained in mixed precision when GPU hardware supported it.

## 4. Preprocessing & Tokenization

Key preprocessing steps:
- Clean unwanted characters and spacing
- Remove extremely short examples
- Tokenize with the FLAN-T5 tokenizer
- Truncate articles to a maximum of 1024 tokens
- Truncate summaries to a maximum of 150 tokens
- Mask padding tokens in labels with -100 so the loss ignores them

During training, padding was handled by DataCollatorForSeq2Seq.

## 5. Training Setup

Training was performed using HuggingFace Seq2SeqTrainer.

Important training parameters:
- Epochs: 4
- Batch size: 4
- Learning rate: 1e-4
- Warmup ratio: 0.06
- Weight decay: 0.01
- Beam search: 4 beams for generation
- Evaluation every epoch
- Metric for model selection: ROUGE-L

The best checkpoint was automatically saved.

## 6. Evaluation

ROUGE scores were used to evaluate summarization quality:
- ROUGE-1
- ROUGE-2
- ROUGE-L
- ROUGE-Lsum

The evaluate library was used for computing metrics.
Predictions and references were decoded using the tokenizer before scoring.

## 7. Inference

An inference helper function was included:

```
summary = summarize(article_text)
print(summary)
```

This function:
1. Adds the task instruction
2. Tokenizes the input
3. Generates a summary using beam search
4. Returns a clean decoded summary

## 8. Running the Notebook

To run the project:

1. Upload the notebook to Kaggle or Colab.
2. Install required libraries:
   ```
   pip install transformers datasets evaluate rouge_score
   ```
3. Download the ILSUM 2024 English dataset.
4. Update dataset paths in the notebook.
5. Run all cells in sequence.

The trained model and tokenizer are saved in the working directory.

## 9. Possible Improvements

Some ideas for extending this project:
- Finetune FLAN-T5-Large or XL for higher accuracy
- Use LoRA for parameter-efficient finetuning
- Add training visualization (loss curves, validation curves)
- Test on other summarization datasets such as CNN/DailyMail

## 10. Repository Structure

```
project/
│
├── english-summarizer.ipynb     # Main notebook
├── README.md                    # Project documentation
└── saved_model/                 # Output directory for the finetuned model
```

## 11. Acknowledgements

- HuggingFace Transformers
- Kaggle platform
- ILSUM 2024 dataset contributors

This project was completed for learning and research purposes.
