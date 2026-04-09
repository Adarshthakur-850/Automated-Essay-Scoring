import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

class Visualizer:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def plot_actual_vs_predicted(self, y_true, y_pred, title="Actual vs Predicted Scores"):
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        plt.xlabel("Actual Score")
        plt.ylabel("Predicted Score")
        plt.title(title)
        plt.savefig(os.path.join(self.save_dir, "actual_vs_predicted.png"))
        plt.close()

    def plot_feature_importance(self, model, feature_names, title="Feature Importance"):
        if not hasattr(model, 'feature_importances_'):
            print("Model does not support feature importance (e.g. Linear Regression). Skipping plot.")
            return

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Take top 20 features
        top_n = min(20, len(indices))
        indices = indices[:top_n]
        
        plt.figure(figsize=(10, 8))
        plt.title(title)
        plt.bar(range(top_n), importances[indices], align="center")
        plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=90)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "feature_importance.png"))
        plt.close()
