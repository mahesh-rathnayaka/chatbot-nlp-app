import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    classification_report,
)
from pathlib import Path

from utils import load_intents
from preprocess import preprocess_text

# Load dataset
intents_path = Path(__file__).resolve().parent.parent / "data" / "intents.json"
patterns, labels, responses = load_intents(str(intents_path))

patterns = [preprocess_text(p) for p in patterns]

# Encode labels
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

# Tokenization
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

encodings = tokenizer(
    patterns,
    padding=True,
    truncation=True,
    return_tensors="pt"
)


class ChatDataset(Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):

        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)


dataset = ChatDataset(encodings, labels_encoded)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(label_encoder.classes_)
)

training_args = TrainingArguments(
    output_dir="models",
    num_train_epochs=5,
    per_device_train_batch_size=8,
    logging_dir="logs",
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

trainer.save_model("models/intent_classifier")

# Evaluation on the available dataset
pred_output = trainer.predict(dataset)
y_true = pred_output.label_ids
y_pred = pred_output.predictions.argmax(axis=1)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
conf_matrix = confusion_matrix(y_true, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", classification_report(y_true, y_pred))