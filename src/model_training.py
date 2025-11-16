# src/model_training.py
from sklearn.kernel_ridge import KernelRidge
from skopt import BayesSearchCV
from src import config

def tune_krr_model(X_train, y_train):
    """Performs Bayesian Search for KRR model."""
    krr = KernelRidge()
    
    bayes_search = BayesSearchCV(
        estimator=krr,
        search_spaces=config.KRR_PARAM_SPACE,
        n_iter=config.BAYESIAN_N_ITER,
        cv=5,
        n_jobs=-1,
        random_state=config.RANDOM_STATE
    )
    
    # y_train ควรเป็น 1D array สำหรับ .fit() ของ BayesSearchCV
    bayes_search.fit(X_train, y_train.ravel()) 
    
    print(f"Best score (neg_MSE or similar): {bayes_search.best_score_}")
    print(f"Best parameters: {bayes_search.best_params_}")
    
    return bayes_search.best_estimator_ # คืนโมเดลที่ดีที่สุด