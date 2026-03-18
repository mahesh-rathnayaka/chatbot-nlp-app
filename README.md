# Transformer-Based NLP Chatbot using BERT

## Project Overview

This project implements an intelligent **Natural Language Processing (NLP) chatbot** using modern **Transformer-based models**.
The chatbot processes user text, understands intent using a fine-tuned **BERT model**, and generates relevant responses.

The system demonstrates key NLP and Machine Learning concepts including:

* Text preprocessing
* Word embeddings
* Transformer-based intent classification
* Conversational response generation
* Model training and evaluation
* Inference via REST API

The chatbot is implemented using **Python**, **NLTK**, and **HuggingFace Transformers**, showcasing an end-to-end NLP pipeline suitable for real-world applications.

---

## Technologies Used

* **Python 3.13+**
* **NLTK** - Natural Language Toolkit for preprocessing
* **HuggingFace Transformers** - BERT model and tokenization
* **BERT** - Bidirectional Encoder Representations from Transformers
* **PyTorch** - Deep learning framework
* **Scikit-learn** - Machine learning metrics and label encoding
* **FastAPI** - REST API backend
* **Uvicorn** - ASGI server for FastAPI

---

## Skills Demonstrated

This project demonstrates the following NLP and ML skills:

### Text Preprocessing
* Tokenization using NLTK
* Stopword removal
* Lemmatization
* Text normalization (lowercasing)

### Transformer Models
* BERT tokenization with padding and truncation
* Fine-tuning BERT for sequence classification
* Transfer learning from pre-trained models

### Machine Learning Pipeline
* Custom PyTorch Dataset class
* Model training using HuggingFace Trainer
* Evaluation metrics (accuracy, precision, recall, confusion matrix)
* Inference on new data

### API Development
* FastAPI REST endpoints
* Query parameter handling
* JSON response formatting

---

## Project Architecture

```
User Input
    ↓
Text Preprocessing (NLTK)
    ↓
BERT Tokenization (HuggingFace)
    ↓
Intent Classification Model (BERT)
    ↓
Response Selection (Random from intent responses)
    ↓
Chatbot Reply (JSON or CLI)
```

---

## Project Structure

```
nlp-chatbot/
│
├── data/
│   └── intents.json                    # Intent and response data
│
├── models/
│   └── intent_classifier/              # Trained BERT model
│       ├── config.json
│       ├── model.safetensors
│       └── training_args.bin
│
├── logs/                               # Training logs
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   # Text preprocessing utilities
│   ├── utils.py                        # Intent loading utilities
│   ├── train_model.py                  # Model training and evaluation
│   └── chatbot.py                      # Inference system
│
├── .venv/                              # Virtual environment (ignored)
├── app.py                              # FastAPI backend
├── download_nltk_resources.py          # NLTK data downloader
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore rules
└── README.md                           # This file
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/mahesh-rathnayaka/chatbot-nlp-app.git
cd chatbot-nlp-app
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1              # Windows PowerShell
source .venv/bin/activate                 # Linux/Mac
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Resources
```bash
python download_nltk_resources.py
```

---

## Dataset

The chatbot uses an **intent-based dataset** stored in [data/intents.json](data/intents.json) where each intent contains:

* **tag** - Intent label (e.g., "greeting", "goodbye", "thanks")
* **patterns** - List of user input examples for this intent
* **responses** - List of possible bot responses for this intent

Example structure:
```json
{
  "intents": [
    {
      "tag": "greeting",
      "patterns": ["Hi", "Hello", "Good morning"],
      "responses": ["Hello!", "Hi there!", "Greetings!"]
    },
    {
      "tag": "goodbye",
      "patterns": ["Bye", "See you later", "Goodbye"],
      "responses": ["Goodbye!", "See you soon!", "Have a great day!"]
    }
  ]
}
```

---

## Training the Model

### Step 1: Train BERT Intent Classifier

```bash
python src/train_model.py
```

This script:
1. Loads intents from [data/intents.json](data/intents.json)
2. Preprocesses text using NLTK
3. Tokenizes with BERT
4. Trains a BERT classification model for 5 epochs
5. Evaluates with metrics (accuracy, precision, recall, confusion matrix)
6. Saves the model to [models/intent_classifier/](models/intent_classifier/)

### Expected Training Output:

```
Training progress: 100%|████████| 185/185 [02:41<00:00, 1.14it/s]
Accuracy: 0.95
Precision: 0.94
Recall: 0.95
Confusion Matrix:
 [[18  0  0]
  [ 0 15  1]
  [ 1  0 20]]
Classification Report:
              precision    recall  f1-score   support
       greeting       0.95      1.00      0.97        19
           ...
```

---

## Usage

### Option 1: Terminal Chat Interface

Run the CLI chatbot:

```bash
python app.py
```

Example conversation:

```
Chatbot is running...
You: Hello
Bot: Hi there! How can I help you?

You: What is your name?
Bot: I am a helpful chatbot!

You: Bye
Bot: Have a great day!

You: quit
(exits)
```

### Option 2: FastAPI REST API

Start the API server:

```bash
uvicorn app:app --reload
```

The server runs on `http://127.0.0.1:8000`

#### API Endpoint

**GET /chat**

Send a message and get a response:

```bash
# Using curl
curl "http://127.0.0.1:8000/chat?message=hello"

# Response
{"response":"Hi there! How can I help you?"}
```

**Interactive API Documentation:**
Visit `http://127.0.0.1:8000/docs` for Swagger UI

---

## Model Details

### Architecture

* **Base Model:** BERT (bert-base-uncased)
* **Task:** Sequence Classification (Intent Detection)
* **Input:** Text sequences (max length: 32 tokens)
* **Output:** Intent class probability distribution

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Learning Rate | 5e-5 (default) |
| Padding | Yes (max_length=32) |
| Truncation | Yes (max_length=32) |

---

## Evaluation Metrics

After training, the model is evaluated on the full dataset with the following metrics:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Percentage of correct predictions |
| **Precision** | True positives / (True positives + False positives) |
| **Recall** | True positives / (True positives + False negatives) |
| **Confusion Matrix** | Table of actual vs predicted classifications |
| **F1-Score** | Harmonic mean of precision and recall |

**Note:** Current evaluation is on training data. For production, implement validation split.

---

## Files Description

| File | Purpose |
|------|---------|
| [data/intents.json](data/intents.json) | Intent dataset with patterns and responses |
| [src/preprocess.py](src/preprocess.py) | Text preprocessing (tokenization, lemmatization, stopword removal) |
| [src/utils.py](src/utils.py) | Utility functions to load intents |
| [src/train_model.py](src/train_model.py) | Model training and evaluation script |
| [src/chatbot.py](src/chatbot.py) | Inference logic and response generation |
| [app.py](app.py) | FastAPI backend and CLI interface |
| [requirements.txt](requirements.txt) | Python dependencies |
| [download_nltk_resources.py](download_nltk_resources.py) | Download NLTK data |

---

## Project Features

✅ **Implemented Features:**
* BERT-based intent classification
* Full NLP preprocessing pipeline (NLTK)
* Model training with HuggingFace Trainer
* Comprehensive evaluation metrics (accuracy, precision, recall, confusion matrix)
* FastAPI REST API backend with `/chat` endpoint
* Terminal CLI interface for interactive chat
* Model packaging and inference system
* Git version control with .gitignore

---

## Possible Improvements

Future enhancements:

* Train/validation/test split for robust evaluation
* Context-aware multi-turn conversations
* Sentiment analysis integration
* Named Entity Recognition (NER)
* Web-based UI (Streamlit or React)
* Integration with larger language models (GPT, LLaMA)
* Confidence scoring for predictions
* User conversation logging
* Continuous model retraining pipeline

---

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'nltk'`
**Solution:** Install dependencies from requirements.txt
```bash
pip install -r requirements.txt
python download_nltk_resources.py
```

### Issue: `RuntimeError: CUDA out of memory`
**Solution:** Use CPU for inference (default) or reduce batch size

### Issue: Model files not found
**Solution:** Run training first
```bash
python src/train_model.py
```

---

## Dependencies

See [requirements.txt](requirements.txt) for full list:
* torch
* transformers
* accelerate
* nltk
* scikit-learn
* numpy
* pandas
* fastapi
* uvicorn

---

## Author

Mahesh Rathnayaka

---

## License

MIT License - Feel free to use this project for educational purposes.

---

## References

* [BERT Paper](https://arxiv.org/abs/1810.04805)
* [HuggingFace Transformers](https://huggingface.co/docs/transformers)
* [PyTorch Documentation](https://pytorch.org/docs)
* [FastAPI Documentation](https://fastapi.tiangolo.com)
* [NLTK Book](https://www.nltk.org/book/)

---

## Learning Resources

NLTK Documentation
https://www.nltk.org/

HuggingFace Transformers
https://huggingface.co/docs/transformers

HuggingFace NLP Course
https://huggingface.co/learn/nlp-course

BERT Research Paper
https://arxiv.org/abs/1810.04805

---

## Author

Mahesh Rathnayaka
Computer Engineering Undergraduate

This project was developed as part of an NLP learning initiative and to demonstrate practical skills in **Machine Learning, NLP, and Transformer models**.

---

## License

This project is released under the MIT License.
