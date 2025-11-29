# Hate Speech Detection Using LSTM

## 🧠 Project Overview

This project uses **Natural Language Processing (NLP)** and **LSTM networks** to classify tweets into:

- Hate Speech
- Offensive Language
- Neither

The goal is to create an automated classifier to detect harmful content in social media posts.

The dataset is publicly available on Kaggle:
[Hate Speech and Offensive Language Dataset](https://www.kaggle.com/datasets/vkrahul/hate-speech-and-offensive-language-dataset)

---

## 📁 Dataset

- Format: CSV
- Columns used: `tweet`, `class`
- Classes: 0 (Hate), 1 (Offensive), 2 (Neither)
- Preprocessing applied:
  - Lowercasing
  - Removing punctuation, URLs, mentions
  - Lemmatization
  - Stopword removal
  - Data augmentation using synonyms

---

## 🔧 Model Architecture

- **Embedding Layer**: Converts words into dense vectors
- **LSTM Layers**:
  - LSTM 100 units (return_sequences=True)
  - LSTM 50 units (return_sequences=True)
  - LSTM 50 units
- **Dense Layer**: 3 units with Softmax activation (for 3 classes)
- Loss function: Sparse Categorical Crossentropy
- Optimizer: Adam
- Metrics: Accuracy

---

## 🚀 Training

- Train-test split: 80%-20%
- Epochs: 10
- Batch size: 32
- Padding: All sequences padded to length 20
- Vocabulary size: 10000
- Augmentation used for class balancing

---

## 📊 Results

- Test accuracy: ~ (fill in after running)
- Sample predictions can be tested using:

```python
tweet = "example tweet text"
encoded = one_hot(tweet, vocab_size)
padded = pad_sequences([encoded], maxlen=20)
prediction = model.predict(padded)
print(prediction)
