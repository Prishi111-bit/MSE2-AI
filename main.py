import json
import os
import pickle
import random
import sys
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import LabelEncoder

for resource in ("punkt", "punkt_tab", "wordnet"):
    nltk.download(resource, quiet=True)

HIDDEN_SIZE = 64
LEARNING_RATE = 0.005
EPOCHS = 600
CONFIDENCE_THRESHOLD = 0.60
INTENTS_FILE = "intents.json"
MODEL_DIR = "model_artifacts"

lemmatizer = WordNetLemmatizer()


def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    return [lemmatizer.lemmatize(tok) for tok in tokens if tok.isalpha()]


def build_vocabulary(intents):
    vocab = set()
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            vocab.update(preprocess(pattern))
    return {word: idx for idx, word in enumerate(sorted(vocab))}


def one_hot(idx, size):
    vec = np.zeros((size, 1))
    vec[idx] = 1.0
    return vec


def tokens_to_one_hot(tokens, vocab):
    size = len(vocab)
    vectors = [one_hot(vocab[t], size) for t in tokens if t in vocab]
    return vectors if vectors else [np.zeros((size, 1))]


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class VanillaRNN:
    def __init__(self, input_size, hidden_size, output_size, lr):
        self.lr = lr
        self.hidden_size = hidden_size

        self.Wxh = np.random.randn(hidden_size, input_size) * 0.1
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.1
        self.Why = np.random.randn(output_size, hidden_size) * 0.1

        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))

    def forward(self, inputs):
        h = np.zeros((self.hidden_size, 1))
        self.inputs = inputs
        self.hs = {0: h.copy()}

        for t, x in enumerate(inputs):
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            self.hs[t + 1] = h.copy()

        y = self.Why @ h + self.by
        return softmax(y)

    def backward(self, probs, target):
        n = len(self.inputs)

        d_y = probs.copy()
        d_y[target] -= 1

        dWhy = d_y @ self.hs[n].T
        dby = d_y

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh = np.zeros_like(self.bh)

        dh = self.Why.T @ d_y

        for t in reversed(range(n)):
            dtanh = (1 - self.hs[t + 1] ** 2) * dh
            dbh += dtanh
            dWxh += dtanh @ self.inputs[t].T
            dWhh += dtanh @ self.hs[t].T
            dh = self.Whh.T @ dtanh

        for grad in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(grad, -5, 5, out=grad)

        self.Wxh -= self.lr * dWxh
        self.Whh -= self.lr * dWhh
        self.Why -= self.lr * dWhy
        self.bh -= self.lr * dbh
        self.by -= self.lr * dby

    def predict(self, inputs):
        return self.forward(inputs)

    def save(self, path):
        np.savez(path,
                 Wxh=self.Wxh,
                 Whh=self.Whh,
                 Why=self.Why,
                 bh=self.bh,
                 by=self.by)

    @classmethod
    def load(cls, path, input_size, hidden_size, output_size, lr):
        data = np.load(path)
        model = cls(input_size, hidden_size, output_size, lr)
        model.Wxh = data["Wxh"]
        model.Whh = data["Whh"]
        model.Why = data["Why"]
        model.bh = data["bh"]
        model.by = data["by"]
        return model


def train_and_save(intents):
    vocab = build_vocabulary(intents)

    tags = [intent["tag"] for intent in intents["intents"]]
    encoder = LabelEncoder()
    encoder.fit(tags)

    training = []
    for intent in intents["intents"]:
        idx = list(encoder.classes_).index(intent["tag"])
        for pattern in intent["patterns"]:
            tokens = preprocess(pattern)
            vectors = tokens_to_one_hot(tokens, vocab)
            training.append((vectors, idx))

    model = VanillaRNN(len(vocab), HIDDEN_SIZE, len(encoder.classes_), LEARNING_RATE)

    for epoch in range(EPOCHS):
        random.shuffle(training)

        for x, y in training:
            probs = model.forward(x)
            model.backward(probs, y)

        if (epoch + 1) % 100 == 0:
            print("Epoch", epoch + 1, "completed")

    os.makedirs(MODEL_DIR, exist_ok=True)

    model.save(os.path.join(MODEL_DIR, "rnn.npz"))

    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)

    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "wb") as f:
        pickle.dump(encoder, f)

    return model, vocab, encoder


def load_model():
    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)

    model = VanillaRNN.load(
        os.path.join(MODEL_DIR, "rnn.npz"),
        len(vocab),
        HIDDEN_SIZE,
        len(encoder.classes_),
        LEARNING_RATE
    )

    return model, vocab, encoder


def get_response(tag, intents):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])


def chat(intents, model, vocab, encoder):
    print("PyBot Ready! Type quit to exit.")

    while True:
        msg = input("You: ").strip()

        if msg.lower() in ["quit", "exit"]:
            break

        tokens = preprocess(msg)
        vectors = tokens_to_one_hot(tokens, vocab)

        probs = model.predict(vectors)

        idx = int(np.argmax(probs))
        conf = float(probs[idx, 0])

        if conf < CONFIDENCE_THRESHOLD:
            print("PyBot: I don't understand.\n")
        else:
            tag = encoder.classes_[idx]
            print("PyBot:", get_response(tag, intents), "\n")


def main():
    with open(INTENTS_FILE) as f:
        intents = json.load(f)

    retrain = "--retrain" in sys.argv

    if retrain or not os.path.exists(MODEL_DIR):
        model, vocab, encoder = train_and_save(intents)
    else:
        model, vocab, encoder = load_model()

    chat(intents, model, vocab, encoder)


if __name__ == "__main__":
    main()