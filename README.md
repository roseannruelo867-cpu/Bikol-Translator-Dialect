# Viracnon and Caramoranon Neural Machine Translation System

## Project Overview

This project develops a Neural Machine Translation (NMT) system that translates local languages, Viracnon and Caramoranon, into English using Machine Learning.

The system uses the Google mT5-small pretrained model with LoRA (Low-Rank Adaptation) fine-tuning to improve translation performance on a low-resource language dataset.

## Project Objectives

- Develop a translation system for Viracnon and Caramoranon.
- Prepare and clean the multilingual dataset.
- Train and fine-tune the mT5-small model using LoRA.
- Evaluate translation performance using standard evaluation metrics.
- Develop a web-based translation application.

## Technologies Used

- Python
- Google Colab
- Google mT5-small
- Hugging Face Transformers
- PEFT / LoRA
- PyTorch
- FastAPI
- HTML and CSS
- SQLite
- SacreBLEU

## Project Phases

### Phase 1: Data Preprocessing
- Load the Excel dataset.
- Clean and normalize text.
- Remove duplicate and empty records.
- Prepare English, Viracnon, and Caramoranon translations.
- Split the dataset into 70% training, 15% validation, and 15% testing.

### Phase 2: Model Training
- Load the pretrained mT5-small model.
- Configure LoRA using PEFT.
- Fine-tune the model for 15 epochs.
- Monitor training and validation loss.
- Save the trained adapter and tokenizer.

### Phase 3: API and Web Application
- Develop a FastAPI backend.
- Create an HTML translation interface.
- Implement translation input and output.
- Provide feedback submission.
- Store user feedback using SQLite.

### Phase 4: Model Evaluation
Evaluate the model using:
- BLEU
- chrF++
- TER
- Translation latency

Compare the pretrained baseline model with the fine-tuned LoRA model.

## Project Structure

```text
Viracnon_Caramoranon_NMT_Project/
│
├── README.md
├── train.py
├── main.py
├── index.html
├── requirements.txt
│
├── data/
│   ├── cleaned_dataset.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── adapter/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
│
├── results/
│   ├── evaluation_metrics.csv
│   └── adapter/
│
└── feedback.db
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the FastAPI application:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

The trained adapter must be available in the expected project directory before running the translation application.

## Model Evaluation

The project uses BLEU, chrF++, and TER to measure translation quality. Actual evaluation scores and training results should be added after successful model training and testing.

## Platform

Google Colab and GitHub

## Project Type

Academic Research / Machine Learning / Natural Language Processing (NLP)
