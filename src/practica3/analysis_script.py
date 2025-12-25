
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Perceptron
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_data(path: str) -> pd.DataFrame:
    """Loads the dataset from the given path."""
    return pd.read_csv(path)

def preprocess_data(df: pd.DataFrame, is_training=True, preprocessor=None):
    """
    Preprocesses the dataframe: handles NaNs, encoding, and scaling.
    
    Args:
        df: Input DataFrame.
        is_training: If True, fits the preprocessor.
        preprocessor: Existing preprocessor pipeline (if is_training=False).
        
    Returns:
        X_processed: Processed features.
        y: Target variable (if 'satisfaction' exists).
        preprocessor: Fitted preprocessor (if is_training=True).
    """
    # Drop unnecessary columns
    drop_cols = ['Unnamed: 0', 'id']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Target encoding
    y = None
    if 'satisfaction' in df.columns:
        le = LabelEncoder()
        y = le.fit_transform(df['satisfaction'])
        df = df.drop(columns=['satisfaction'])
    
    # Identify feature types
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = df.select_dtypes(include=['object']).columns

    if is_training:
        # Create preprocessor pipeline
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        X_processed = preprocessor.fit_transform(df)
    else:
        if preprocessor is None:
            raise ValueError("Preprocessor must be provided for testing data.")
        X_processed = preprocessor.transform(df)
        
    return X_processed, y, preprocessor

def perform_clustering_eda(X_processed, n_clusters=3):
    """
    Performs K-Means clustering to identify groups in the data.
    Returns the KMeans model and cluster labels.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    clusters = kmeans.fit_predict(X_processed)
    return kmeans, clusters

def train_perceptron_grid_search(X_train, y_train):
    """
    Trains a Perceptron using GridSearchCV to find best hyperparameters.
    """
    perceptron = Perceptron(random_state=42)
    
    # Hyperparameters to tune
    param_grid = {
        'penalty': [None, 'l2', 'l1', 'elasticnet'],
        'alpha': [0.0001, 0.001, 0.01, 0.1],
        'max_iter': [1000, 2000],
        'eta0': [1.0, 0.1, 0.01]
    }
    
    grid_search = GridSearchCV(perceptron, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and returns metrics.
    """
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return accuracy, report, cm

if __name__ == "__main__":
    print("This script is intended to be imported by the notebook.")
