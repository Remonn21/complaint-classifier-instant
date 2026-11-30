import json
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).parent / "model"
MAX_PIECES = 256
MAX_CHARS = 10_000
# on the test pile, answers under 70% were right only about half the time (stage 7)
UNSURE_BELOW = 0.70

NLTK_STOP = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


class InputError(ValueError):
    pass


def dataset_style(text):
    # the Kaggle text was lowercased, had punctuation, numbers and NLTK stop words removed and WordNet base forms,
    # so typed text gets the same treatment or the model sees words it never trained on
    words = re.sub(r"[^a-z]+", " ", text.lower()).split()
    return " ".join(lemmatizer.lemmatize(w) for w in words if w not in NLTK_STOP and not re.fullmatch(r"x{2,}", w))


class Predictor:
    def __init__(self, model_dir=MODEL_DIR, threads=None):
        self.labels = json.loads((model_dir / "labels.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_PIECES)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or int(os.environ.get("MODEL_THREADS", "2"))
        self.session = ort.InferenceSession(str(model_dir / "distilbert_int8.onnx"), options, providers=["CPUExecutionProvider"])
        # WordNet loads lazily on first use and that first load isn't thread safe, so I trigger it here once
        dataset_style("payments")

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise InputError("Please type a complaint first.")
        if len(text) > MAX_CHARS:
            raise InputError(f"That's {len(text):,} characters. Please keep it under {MAX_CHARS:,}.")
        clean = dataset_style(text)
        if not clean:
            raise InputError("I couldn't find any words to read. Please describe the problem in English.")
        pieces = self.tokenizer.encode(clean)
        logits = self.session.run(None, {"input_ids": np.array([pieces.ids], dtype="int64"),
                                         "attention_mask": np.array([pieces.attention_mask], dtype="int64")})[0][0]
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        best = int(probs.argmax())
        return {
            "probs": {label: float(p) for label, p in zip(self.labels, probs)},
            "team": self.labels[best],
            "confidence": float(probs[best]),
            "unsure": float(probs[best]) < UNSURE_BELOW,
            "clean_text": clean,
        }
