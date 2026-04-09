import os

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
TRAIN_DATA_PATH = os.path.join(DATA_DIR, 'training_set_rel3.tsv')  # Assumes ASAP-AES dataset
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
PLOTS_DIR = os.path.join(PROJECT_ROOT, 'plots')

# Model paths
MODEL_PATH = os.path.join(MODELS_DIR, 'essay_scorer_model.pkl')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')

# Parameters
RANDOM_SEED = 42
TEST_SIZE = 0.2
