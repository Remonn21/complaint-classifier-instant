# Complaint Classifier

Reads a customer's bank complaint and picks which of 5 teams should handle it: credit card, credit reporting, debt collection, mortgages and loans, or retail banking. It shows how sure it is for each team, and says "not sure" when it's below 70%.

![Complaint Classifier](screenshot.png)

I trained and compared 4 models on about 123,000 U.S. consumer complaints (CFPB): SimpleRNN, LSTM, GRU and a fine-tuned DistilBERT. DistilBERT won, with a macro F1 of 0.84 on the test set. I then shrank it from 268 MB to 68 MB with int8 quantization, and it answers in about 13 ms on a CPU.

## Technologies

- **Training:** TensorFlow / Keras (SimpleRNN, LSTM, GRU), PyTorch, Hugging Face Transformers (DistilBERT), scikit-learn, NLTK, Kaggle GPU
- **Model:** ONNX, ONNX Runtime with int8 quantization, Hugging Face Tokenizers
- **App:** Gradio, Python
- **Deploy:** Docker, Coolify

## Run it

```bash
cd app
docker build -t complaint-classifier .
docker run -p 7860:7860 complaint-classifier
```

Then open http://localhost:7860.

Training and test results are in [`results/`](results/).

Data: [Consumer Complaints dataset for NLP](https://www.kaggle.com/datasets/shashwatwork/consume-complaints-dataset-fo-nlp) on Kaggle, from the U.S. Consumer Financial Protection Bureau.
