# src/evaluation.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from src import config

def run_stability_check(X, y, model):
    """Runs the model over multiple random splits to check stability."""
    print("Running stability check...")
    scores_mse, scores_rmse, scores_mae, scores_r2 = [], [], [], []
    
    for i in range(config.STABILITY_ITERATIONS):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=100 + i
        )
        
        # Transform data (ต้องทำทุกครั้งใน loop)
        pt_X = PowerTransformer(method='yeo-johnson', standardize=True)
        pt_y = PowerTransformer(method='yeo-johnson', standardize=True)
        
        X_train_t = pt_X.fit_transform(X_train)
        y_train_t = pt_y.fit_transform(y_train.reshape(-1, 1))
        X_test_t = pt_X.transform(X_test)
        
        # Fit model on this split's training data
        model.fit(X_train_t, y_train_t.ravel())
        
        # Predict and inverse transform
        y_pred_t = model.predict(X_test_t)
        y_pred_original = pt_y.inverse_transform(y_pred_t.reshape(-1, 1))
        
        # Calculate metrics
        scores_mse.append(mean_squared_error(y_test, y_pred_original))
        scores_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred_original)))
        scores_mae.append(mean_absolute_error(y_test, y_pred_original))
        scores_r2.append(r2_score(y_test, y_pred_original))

    results = {
        'mse': scores_mse, 'rmse': scores_rmse, 
        'mae': scores_mae, 'r2': scores_r2,
        'final_y_test': y_test, # เก็บค่า test/pred ของรอบสุดท้ายไว้พล็อต
        'final_y_pred': y_pred_original
    }
    print("Stability check complete.")
    print(f"Average MAE: {np.mean(scores_mae):.4f} +/- {np.std(scores_mae):.4f}")
    print(f"Average R2:  {np.mean(scores_r2):.4f} +/- {np.std(scores_r2):.4f}")
    
    return results

def plot_stability_metrics(results):
    """Plots metrics over stability iterations."""
    plt.figure(figsize=(20, 10), dpi=300)
    metrics_to_plot = ['mse', 'rmse', 'mae', 'r2']
    
    for i, metric in enumerate(metrics_to_plot, 1):
        plt.subplot(2, 2, i)
        plt.plot(range(config.STABILITY_ITERATIONS), results[metric], marker="o", linestyle="dashed")
        plt.title(f'{metric.upper()} over iterations')
        plt.xlabel("Iterations")
        plt.ylabel(metric.upper())
        plt.grid(False)
        
    plt.savefig(os.path.join(config.FIGURES_PATH, "stability_metrics.png"))
    print(f"Saved stability plot to {config.FIGURES_PATH}")
    plt.show()

def plot_actual_vs_predicted(y_test, y_pred):
    """Plots a scatter plot of actual vs. predicted values."""
    plt.figure(figsize=(10, 6), dpi=300)
    sns.regplot(x=y_test, y=y_pred, color='b', scatter_kws={'color': 'g'}, label='Predictions (Regression Line)')
    plt.plot(y_test, y_test, color='r', linestyle='--', label='Actual Value Line (y=x)')
    plt.xlabel("Actual Value")
    plt.ylabel("Predicted Value")
    plt.title('Actual vs. Predictions')
    plt.legend()
    plt.grid(False)
    plt.savefig(os.path.join(config.FIGURES_PATH, "actual_vs_predicted.png"))
    print(f"Saved actual vs. predicted plot to {config.FIGURES_PATH}")
    plt.show()

def plot_residuals(y_test, y_pred):
    """Plots the residual plot."""
    residuals = y_test.flatten() - y_pred.flatten()
    plt.figure(figsize=(10, 6), dpi=300)
    plt.scatter(y_test, residuals, alpha=0.7, color='red', label='Residuals')
    # ... (โค้ดพล็อต residual เดิมของคุณ) ...
    plt.axhline(0, color='black', linewidth=2, linestyle='--', label='Zero Line')
    plt.xlabel("Actual Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.legend()
    plt.grid(False)
    plt.savefig(os.path.join(config.FIGURES_PATH, "residual_plot.png"))
    print(f"Saved residual plot to {config.FIGURES_PATH}")
    plt.show()