
# Automated Essay Scoring System

## Overview

The Automated Essay Scoring (AES) System is a machine learning-based application designed to evaluate and assign scores to essays automatically. The system leverages Natural Language Processing (NLP) and Deep Learning techniques to analyze textual content and predict scores that closely align with human grading.

This project aims to reduce manual effort in evaluating essays while ensuring consistency, scalability, and fairness in assessment.

---

## Problem Statement

Manual essay grading is:

- Time-consuming and labor-intensive
- Subject to human bias and inconsistency
- Difficult to scale for large datasets or online platforms

The goal of this project is to build an intelligent system capable of:

- Understanding essay structure and semantics
- Extracting meaningful linguistic features
- Predicting accurate scores automatically

---

## Objectives

- Develop an end-to-end machine learning pipeline for essay scoring
- Apply NLP techniques for text preprocessing and feature extraction
- Train predictive models to estimate essay scores
- Evaluate model performance using appropriate metrics
- Provide a scalable and automated solution for educational systems

---

## Key Features

- Automated essay evaluation using machine learning
- Text preprocessing and normalization pipeline
- Feature engineering including linguistic and statistical features
- Model training and evaluation
- Scalable and reusable architecture

---

## Dataset

The project utilizes the **ASAP (Automated Student Assessment Prize)** dataset from Kaggle.

Dataset characteristics:

- Essays written by students (Grade 7–10)
- Multiple essay prompts (1–8)
- Human-annotated scores
- Varying essay lengths and complexity

AES systems typically treat this as a supervised learning problem where textual input is mapped to numerical scores. :contentReference[oaicite:1]{index=1}

---

## Project Architecture

The system follows a structured pipeline:

1. Data Collection
2. Data Preprocessing
3. Feature Extraction
4. Model Training
5. Evaluation
6. Prediction

### Workflow

```

Input Essay → Preprocessing → Feature Extraction → Model → Score Prediction

```

---

## Data Preprocessing

- Removal of special characters and punctuation
- Lowercasing text
- Stopword removal
- Tokenization
- Handling missing values

Additional enhancements:

- Word count
- Sentence count
- Average word length
- Part-of-speech features

---

## Feature Engineering

To convert textual data into numerical form:

- Count Vectorization / TF-IDF
- Word embeddings (Word2Vec / GloVe)
- Statistical features (length, structure)

Machine learning models require numerical representations of text to function effectively. :contentReference[oaicite:2]{index=2}

---

## Model Development

The system may include:

### Traditional ML Models
- Linear Regression
- Support Vector Regression (SVR)
- Random Forest

### Deep Learning Models
- LSTM (Long Short-Term Memory)
- Neural Networks with embedding layers

Deep learning models are particularly effective because they capture semantic relationships in text using embeddings and sequence modeling. :contentReference[oaicite:3]{index=3}

---

## Evaluation Metrics

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Quadratic Weighted Kappa (QWK)

QWK is commonly used in essay scoring tasks to measure agreement between predicted and human scores.

---

## Tech Stack

### Programming Language
- Python

### Libraries & Frameworks
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- NLTK / SpaCy

### Tools
- Jupyter Notebook / Google Colab
- Git & GitHub

---

## Project Structure

```

Automated-Essay-Scoring/
│
├── data/
├── notebooks/
├── models/
├── src/
├── app.py
├── requirements.txt
└── README.md

````

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Adarshthakur-850/Automated-Essay-Scoring.git
cd Automated-Essay-Scoring
````

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the main script or notebook:

```bash
python app.py
```

Or open Jupyter Notebook:

```bash
jupyter notebook
```

Provide an essay input to receive a predicted score.

---

## Results

* The model demonstrates the ability to approximate human grading
* Performance improves with feature engineering and deep learning models
* Neural networks outperform traditional ML models in capturing semantic meaning

---

## Applications

* Online education platforms
* Automated grading systems
* Writing evaluation tools
* EdTech platforms

---

## Future Enhancements

* Integration with web interface (Flask / FastAPI)
* Transformer-based models (BERT, GPT)
* Multi-dimensional scoring (grammar, coherence, vocabulary)
* Real-time feedback system
* Deployment using Docker and CI/CD

---

## Challenges

* Handling subjective nature of essay grading
* Dataset imbalance
* Generalization across different essay topics
* Bias in training data

---

## Conclusion

This project demonstrates how machine learning and NLP can be applied to automate essay evaluation. By combining preprocessing, feature engineering, and advanced models, the system provides a scalable solution for educational assessment.

---

## Author

Adarsh Thakur

* GitHub: [https://github.com/Adarshthakur-850](https://github.com/Adarshthakur-850)

---

## License

This project is open-source and available under the MIT License.
