import json

def load_intents(path):

    with open(path) as file:
        data = json.load(file)

    patterns = []
    labels = []
    responses = {}

    for intent in data["intents"]:

        tag = intent["tag"]
        responses[tag] = intent["responses"]

        for pattern in intent["patterns"]:
            patterns.append(pattern)
            labels.append(tag)

    return patterns, labels, responses