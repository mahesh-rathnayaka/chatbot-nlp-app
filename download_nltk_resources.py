import nltk

resources = ["punkt_tab", "stopwords", "wordnet"]
for r in resources:
    nltk.download(r)

print("NLTK resources downloaded successfully.")
