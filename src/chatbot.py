import random
from pathlib import Path

import torch
from transformers import BertTokenizer, BertForSequenceClassification

try:
    from .preprocess import preprocess_text
    from .utils import load_intents
except ImportError:
    from preprocess import preprocess_text
    from utils import load_intents

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "intent_classifier"
INTENTS_PATH = BASE_DIR / "data" / "intents.json"

# Load model and tokenizer
model = BertForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.eval()
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Load intents data
patterns, labels, responses = load_intents(str(INTENTS_PATH))
intent_classes = sorted(set(labels))


def predict_intent(text):
    text = preprocess_text(text)

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted = torch.argmax(logits, dim=1).item()

    return intent_classes[predicted]


def chatbot_reply(text):
    tag = predict_intent(text)

    return random.choice(responses[tag])
