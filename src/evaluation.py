import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, cohen_kappa_score

class Evaluator:
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        
        # QWK requires integer scores
        y_true_int = np.round(y_true).astype(int)
        y_pred_int = np.round(y_pred).astype(int)
        qwk = cohen_kappa_score(y_true_int, y_pred_int, weights='quadratic')
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'QWK': qwk
        }

    @staticmethod
    def print_metrics(metrics):
        print("Evaluation Metrics:")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"MAE:  {metrics['MAE']:.4f}")
        print(f"QWK:  {metrics['QWK']:.4f}")
