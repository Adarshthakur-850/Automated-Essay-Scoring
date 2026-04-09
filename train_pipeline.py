import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from src import config
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureEngineer
from src.modeling import EssayScorer
from src.evaluation import Evaluator
from src.visualization import Visualizer

def main():
    print("Loading data...")
    # Attempt to load data, handle if file not found
    if not os.path.exists(config.TRAIN_DATA_PATH):
        print(f"Error: dataset not found at {config.TRAIN_DATA_PATH}")
        print("Please download the ASAP-AES dataset (training_set_rel3.tsv) and place it in the data/ folder.")
        # Create dummy data for demonstration if real data is missing
        print("Creating dummy data for demonstration...")
        data = {
            'essay_id': range(1, 101),
            'essay_set': [1]*100,
            'essay': ["This is a sample essay. It is not very long."]*50 + ["This is a better essay with more complex vocabulary and better structure."]*50,
            'domain1_score': np.random.randint(1, 11, 100)
        }
        df = pd.DataFrame(data)
    else:
        try:
            df = pd.read_csv(config.TRAIN_DATA_PATH, sep='\t', encoding='ISO-8859-1')
        except Exception as e:
            print(f"Error loading data: {e}")
            return

    # Filter for a specific essay set (e.g., Set 1) to simplify the problem
    # In a full system, you'd likely train separate models or one large model with set integration
    essay_set_id = 1
    df = df[df['essay_set'] == essay_set_id].copy()
    print(f"Processing Essay Set {essay_set_id} with {len(df)} samples.")

    # 1. Feature Engineering
    print("Extracting features...")
    fe = FeatureEngineer()
    
    # Handcrafted features
    features_df = fe.create_feature_set(df)
    
    # TF-IDF features
    print("Fitting TF-IDF...")
    preprocessed_essays = [fe.preprocessor.preprocess(text) for text in df['essay']]
    fe.fit_tfidf(preprocessed_essays)
    tfidf_matrix = fe.transform_tfidf(preprocessed_essays)
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=fe.tfidf_vectorizer.get_feature_names_out())
    
    # Combine features
    X = pd.concat([features_df, tfidf_df], axis=1)
    y = df['domain1_score']

    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED)

    # 3. Model Training
    print("Training model (Random Forest)...")
    scorer = EssayScorer(model_type='rf', random_state=config.RANDOM_SEED)
    scorer.fit(X_train, y_train)

    # 4. Evaluation
    print("Evaluating model...")
    y_pred = scorer.predict(X_test)
    metrics = Evaluator.calculate_metrics(y_test, y_pred)
    Evaluator.print_metrics(metrics)

    # 5. Visualization
    print("Generating plots...")
    viz = Visualizer(config.PLOTS_DIR)
    viz.plot_actual_vs_predicted(y_test, y_pred)
    # Feature importance limited to handcrafted + top tfidf
    # It might be too large to plot all, so we might skip or limit
    # scorer.model is the pipeline or model. If RF, we can plot.
    if scorer.model_type == 'rf':
        viz.plot_feature_importance(scorer.model, X.columns, title="Top 20 Feature Importance")

    # 6. Save Artifacts
    print("Saving model and artifacts...")
    if not os.path.exists(config.MODELS_DIR):
        os.makedirs(config.MODELS_DIR)
        
    joblib.dump(scorer.model, config.MODEL_PATH)
    joblib.dump(fe.tfidf_vectorizer, config.VECTORIZER_PATH)
    
    print("Done!")

if __name__ == "__main__":
    main()
