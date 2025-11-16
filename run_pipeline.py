# run_pipeline.py
import os
import numpy as np
from src import config
from src.data_processing import load_data, prepare_data, split_data, transform_data
from src.model_training import tune_krr_model
from src.evaluation import run_stability_check, plot_stability_metrics, plot_actual_vs_predicted, plot_residuals
from src.utils import check_distribution

def main():
    # --- 0. Setup ---
    # สร้างโฟลเดอร์สำหรับเก็บผลลัพธ์ถ้ายังไม่มี
    os.makedirs(config.FIGURES_PATH, exist_ok=True)
    os.makedirs(config.RESULTS_PATH, exist_ok=True)

    # --- 1. Load Data ---
    print("Loading data...")
    data = load_data(config.DATA_PATH)
    
    # --- 2. EDA (Optional) ---
    print("Checking target distribution...")
    check_distribution(data, config.TARGET_COLUMN)
    # (โค้ดพล็อต histogram/QQ-plot สามารถย้ายไปไว้ใน evaluation.py และเรียกใช้ที่นี่ได้)

    # --- 3. Data Preparation ---
    print("Preparing data...")
    X, y = prepare_data(data)
    
    # สังเกต: เราใช้ X_train, y_train จาก split *แรก* เพื่อจูนโมเดล
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    X_train_t, X_test_t, y_train_t, pt_X, pt_y = transform_data(
        X_train, X_test, y_train
    )

    # --- 4. Model Tuning ---
    print("Tuning KRR model with Bayesian Optimization...")
    best_krr_model = tune_krr_model(X_train_t, y_train_t)
    
    # --- 5. Model Stability Evaluation ---
    # ใช้ X, y (ข้อมูลทั้งหมด) เพื่อให้ฟังก์ชัน stability check
    # ทำการ split เองภายใน loop
    stability_results = run_stability_check(X, y, best_krr_model)

    # --- 6. Plotting Results ---
    print("Generating plots...")
    plot_stability_metrics(stability_results)
    
    # พล็อต Actual vs Pred และ Residuals จาก *รอบสุดท้าย* ของ stability check
    final_y_test = stability_results['final_y_test']
    final_y_pred = stability_results['final_y_pred']
    
    plot_actual_vs_predicted(final_y_test, final_y_pred)
    plot_residuals(final_y_test, final_y_pred)
    
    print("Pipeline finished successfully!")

if __name__ == "__main__":
    main()