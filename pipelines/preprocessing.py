"""DEPRECATED legacy helper: fits imputation/scaling on the full dataset
before splitting, which leaks test-set statistics into training. Not used by
src/train.py or the API; use the pipeline-contained preprocessing in
src/train.py / src/evaluate_tabular.py instead.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df, target_column):

    X = df.drop(columns=[target_column])
    y = df[target_column]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test, scaler