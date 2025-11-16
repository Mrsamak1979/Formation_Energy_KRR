# src/data_processing.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from src import config # Import config

def load_data(path):
    """Loads data from a CSV file."""
    return pd.read_csv(path, index_col=0)

def prepare_data(df):
    """Separates features (X) and target (y)."""
    X = df.drop([config.TARGET_COLUMN], axis=1).values
    y = df[config.TARGET_COLUMN].values.reshape(-1, 1)
    return X, y

def split_data(X, y):
    """Splits data into train and test sets."""
    return train_test_split(
        X, y, 
        test_size=config.TEST_SIZE, 
        random_state=config.RANDOM_STATE
    )

def transform_data(X_train, X_test, y_train):
    """Applies Yeo-Johnson transformation."""
    pt_X = PowerTransformer(method='yeo-johnson', standardize=True)
    pt_y = PowerTransformer(method='yeo-johnson', standardize=True)
    
    X_train_t = pt_X.fit_transform(X_train)
    y_train_t = pt_y.fit_transform(y_train.reshape(-1, 1))
    
    X_test_t = pt_X.transform(X_test)
    
    # คืนตัว transformers ไปด้วยเพื่อใช้ inverse_transform ภายหลัง
    return X_train_t, X_test_t, y_train_t, pt_X, pt_y