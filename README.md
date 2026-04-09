<<<<<<< HEAD
# Automated Essay Scoring

A machine learning project to automatically evaluate and score student essays using NLP techniques.

## Project Structure

```
Automated Essay Scoring/
├── data/                   # Dataset folder (place training_set_rel3.tsv here)
├── models/                 # Saved models (pkl files)
├── plots/                  # Generated analysis plots
├── src/                    # Source code modules
│   ├── config.py           # Configuration parameters
│   ├── preprocessing.py    # Text cleaning and tokenization
│   ├── feature_engineering.py # Feature extraction (TF-IDF, readability)
│   ├── modeling.py         # Model definitions (Linear Regression, Random Forest)
│   ├── evaluation.py       # Scoring metrics (RMSE, QWK)
│   └── visualization.py    # Plotting utilities
├── train_pipeline.py       # Main script to train the model
├── inference.py            # Script to score new essays
└── requirements.txt        # Project dependencies
```

## Setup Instructions

1.  **Clone the repository** (if applicable) or download the project files.
2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Download NLTK/SpaCy data** (The scripts will attempt to download automatically, but you may need to run):
    ```bash
    python -m spacy download en_core_web_sm
    ```

## Dataset

This project uses the **ASAP-AES (Automated Student Assessment Prize - Automated Essay Scoring)** dataset.
- Download `training_set_rel3.tsv`.
- Place it in the `data/` folder.

*Note: If the dataset is not found, the training pipeline will generate dummy data for demonstration purposes.*

## Usage

### Training

To train the model and save artifacts:

```bash
python train_pipeline.py
```

This will:
- Load and preprocess the data.
- Extract linguistic and TF-IDF features.
- Train a Random Forest Regressor.
- Evaluate the model and print RMSE/QWK scores.
- Save the trained model to `models/` and plots to `plots/`.

### Inference

To score new essays:

```bash
python inference.py
```

Enter essay text when prompted to get a predicted score.

## Features

- **Preprocessing**: Tokenization, lemmatization, stopword removal.
- **Feature Engineering**:
    - **Readability**: Word count, sentence length, avg word length.
    - **Linguistic**: Polarity, subjectivity.
    - **TF-IDF**: N-gram features.
- **Model**: Random Forest Regressor (configurable).
- **Evaluation**: Quadratic Weighted Kappa (QWK), RMSE, MAE.
=======
# Automated-Essay-Scoring
ml project
>>>>>>> fc777560230277604f41b1197a8356b6cef55d0a
