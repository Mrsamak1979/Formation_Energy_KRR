# src/config.py
import os
import skopt
from skopt.space import Real, Categorical, Integer

# Paths
# PROJECT_ROOT จะชี้ไปที่ 'my_ml_project'
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "data_final_ABCDE.csv")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results")
FIGURES_PATH = os.path.join(PROJECT_ROOT, "figures")

# Data
TARGET_COLUMN = "formation_energy_per_atom"

# Model & Evaluation
TEST_SIZE = 0.2
RANDOM_STATE = 42
BAYESIAN_N_ITER = 30
STABILITY_ITERATIONS = 30

# KRR Hyperparameter Space
KRR_PARAM_SPACE = {
    "alpha": Real(1e-6, 1e1, prior="log-uniform"),
    "kernel": Categorical(["rbf", "poly"]),
    "gamma": Real(1e-4, 1e1, prior="log-uniform"),
    "degree": Integer(1, 4)
}