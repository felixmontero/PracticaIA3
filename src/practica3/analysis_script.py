
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

def load_data(path: str) -> pd.DataFrame:
    """Loads the dataset from the given path."""
    return pd.read_csv(path)

def preprocess_data(df: pd.DataFrame, is_training=True, preprocessor=None):
    """
    Preprocesses the dataframe per specific academic requirements:
    1. Drops 'Unnamed: 0', 'id'.
    2. Imputes NaNs (Median).
    3. Ordinal Encoding for 'Class'.
    4. OneHot Encoding for Nominal vars.
    5. Scalar for Numeric vars.
    """
    # 1. Drop unnecessary columns
    drop_cols = ['Unnamed: 0', 'id']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Target encoding
    y = None
    if 'satisfaction' in df.columns:
        # Map satisfaction manually or use LabelEncoder (Target requirement: Binary)
        # Assuming 'satisfied' vs 'neutral or dissatisfied'
        df['satisfaction'] = df['satisfaction'].apply(lambda x: 1 if x == 'satisfied' else 0)
        y = df['satisfaction']
        df = df.drop(columns=['satisfaction'])
    
    # 3. Manual Ordinal Encoding for Class
    class_mapping = {'Eco': 1, 'Eco Plus': 2, 'Business': 3}
    if 'Class' in df.columns:
        df['Class'] = df['Class'].map(class_mapping)

    # Identify feature types
    # Note: 'Class' is now numeric (ordinal)
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = df.select_dtypes(include=['object']).columns

    if is_training:
        # Create preprocessor pipeline
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')), # Requirement: Median for delays
            ('scaler', StandardScaler()) # Requirement: Scaling
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first')) # Requirement: drop_first=True equivalent (or implied to avoid colinearity)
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

# --- EDA Functions ---

def plot_correlation_heatmap(df: pd.DataFrame):
    """Generates a heatmap of correlations."""
    # We need to temporarily encode categorical vars to see correlations or distinct them
    # For simplicity, we stick to numeric columns + encoded Class
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(12, 10))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.show()

def perform_clustering_elbow(X_processed, k_range=(2, 6)):
    """
    Computes KMeans for a range of k to allow Elbow Method analysis.
    Returns the inertias for plotting.
    """
    inertias = []
    models = {}
    for k in range(k_range[0], k_range[1]):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(X_processed)
        inertias.append(kmeans.inertia_)
        models[k] = kmeans
        
    return range(k_range[0], k_range[1]), inertias, models

def plot_elbow(k_values, inertias):
    """Plots the Elbow curve."""
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertias, 'bo-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.show()

# --- Modeling Functions ---

def train_model_grid_search(model, param_grid, X_train, y_train):
    """
    Generic function to train any model using GridSearchCV.
    """
    grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and returns metrics.
    """
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return accuracy, f1, cm

if __name__ == "__main__":
    print("This script is intended to be imported by the notebook.")

