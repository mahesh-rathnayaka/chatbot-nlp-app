# Transformer-Based NLP Chatbot using BERT

## Project Overview

This project implements an intelligent **Natural Language Processing (NLP) chatbot** using modern **Transformer-based models**.
The chatbot processes user text, understands intent using a fine-tuned **BERT model**, and generates relevant responses.

The system demonstrates key NLP and Machine Learning concepts including:

* Text preprocessing
* Word embeddings
* Transformer-based intent classification
* Conversational response generation

The chatbot is implemented using **Python**, **NLTK**, and **HuggingFace Transformers**, showcasing an end-to-end NLP pipeline suitable for real-world applications.

---

## Technologies Used

* Python
* NLTK
* HuggingFace Transformers
* BERT (Bidirectional Encoder Representations from Transformers)
* PyTorch
* Scikit-learn
* FastAPI (optional API deployment)

---

## Skills Demonstrated

This project demonstrates the following NLP and ML skills:

### Text Preprocessing

* Tokenization
* Stopword removal
* Lemmatization
* Text normalization

### Word Embeddings

* Contextual embeddings generated using BERT

### Transformer Models

* Fine-tuning BERT for intent classification
* Transformer-based NLP pipeline using HuggingFace

### Machine Learning Pipeline

* Data preprocessing
* Model training
* Model evaluation
* Inference system

---

## Project Architecture

User Input
↓
Text Preprocessing (NLTK)
↓
BERT Tokenization (HuggingFace)
↓
Intent Classification Model (BERT)
↓
Response Selection
↓
Chatbot Reply

---

## Project Structure

```
nlp-chatbot/
│
├── data/
│   └── intents.json
│
├── models/
│   └── intent_classifier/
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── chatbot.py
│   └── utils.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Dataset

The chatbot uses an **intent-based dataset** where each intent contains:

* Tag (intent label)
* Example user patterns
* Possible responses

Example:

```
{
 "tag": "greeting",
 "patterns": ["Hi", "Hello", "Good morning"],
 "responses": ["Hello!", "Hi there!", "Greetings!"]
}
```

---

## Installation

### 1. Clone the repository

```
git clone https://github.com/yourusername/nlp-chatbot.git
cd nlp-chatbot
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Download NLTK resources

Run the following in Python:

```
import nltk

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
```

---

## Training the Model

Train the BERT intent classifier:

```
python src/train_model.py
```

The trained model will be saved inside the **models/** directory.

---

## Running the Chatbot

Start the chatbot using:

```
python app.py
```

Example conversation:

```
You: Hello
Bot: Hi there!

You: Thanks
Bot: You're welcome!

You: Bye
Bot: Have a great day!
```

---

## API Deployment (Optional)

The chatbot can also be deployed using **FastAPI**.

Run the API server:

```
uvicorn app:app --reload
```

Open in browser:

```
http://127.0.0.1:8000/docs
```

This provides an interactive API interface.

---

## Model Details

Model Used:

BERT Base Uncased

Features:

* 12 transformer layers
* 768 hidden size
* 12 attention heads

The model is fine-tuned for **intent classification** using labeled conversational data.

---

## Evaluation

Model performance can be evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Example:

```
from sklearn.metrics import classification_report
print(classification_report(y_true, y_pred))
```

---

## Possible Improvements

Future improvements include:

* Context-aware conversations
* Multi-turn dialogue handling
* Sentiment analysis integration
* Named Entity Recognition
* Web-based UI (Streamlit)
* Integration with large language models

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
