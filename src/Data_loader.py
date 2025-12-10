import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class SunspotDataLoader:
    def __init__(self, filepath, window_size=50):
        self.filepath = filepath
        self.window_size = window_size
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

    def load_and_preprocess(self):
        # Load dataset
        try:
            df = pd.read_csv(self.filepath)
        except Exception as e:
            print(f"Error reading CSV file: {e}")
            return None, None

        print(f"\nSuccessfully loaded CSV. Columns found: {df.columns.tolist()}")

        # 1. Identify the Target Column (The value we want to predict)
        # We look for common names used in different sunspot datasets
        possible_targets = ['counts', 'Sunspots', 'Monthly Mean Total Sunspot Number', 'Number']
        target_col = None
        
        for col in possible_targets:
            if col in df.columns:
                target_col = col
                break
        
        # Fallback: If we can't guess the name, use the last numerical column
        if target_col is None:
            # Select only numerical columns
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                target_col = num_cols[-1]
                print(f"WARNING: Could not identify target column by name. Using last numerical column: '{target_col}'")
            else:
                raise ValueError("Could not find any numerical column in the CSV to predict!")
        else:
            print(f"Target column selected: '{target_col}'")

        # 2. Identify Feature Columns (Input data)
        # The original code expected specific metadata columns. We check if they exist.
        rich_features = ['counts', 'nobs', 'date_frac', 'std']
        
        if set(rich_features).issubset(df.columns):
            print("Dataset type: Multivariate (Rich Daily Data detected)")
            # Slice only if dataset is long enough (Daily data usually >70k rows)
            if len(df) > 60000:
                 print("Slicing last part of the large dataset...")
                 df = df.iloc[60000:].reset_index(drop=True)
            
            # Use specific features
            features = df[rich_features].values
            target = df[[target_col]].values
        else:
            print("Dataset type: Univariate (Simple Data detected)")
            # If we don't have the extra metadata, we just use the sunspot count itself as the feature
            # This allows the model to run on simple Date/Value CSVs
            features = df[[target_col]].values
            target = df[[target_col]].values

        return features, target

    def prepare_data(self, features, target):
        # Split train (80%) and test (20%)
        train_size = int(len(features) * 0.8)
        train_features = features[:train_size]
        test_features = features[train_size:]
        train_target = target[:train_size]
        test_target = target[train_size:]

        # Scale data
        train_features_scaled = self.feature_scaler.fit_transform(train_features)
        test_features_scaled = self.feature_scaler.transform(test_features)
        
        train_target_scaled = self.target_scaler.fit_transform(train_target)
        test_target_scaled = self.target_scaler.transform(test_target)

        # Create sliding windows for Train
        X_train, y_train = self._create_windows(train_features_scaled, train_target_scaled)
        
        # Create sliding windows for Test (concatenating window overlap)
        # We need the last 'window_size' of train data to predict the first point of test data
        full_features = np.concatenate((train_features[-self.window_size:], test_features), axis=0)
        full_target = np.concatenate((train_target[-self.window_size:], test_target), axis=0)
        
        full_features_scaled = self.feature_scaler.transform(full_features)
        full_target_scaled = self.target_scaler.transform(full_target)
        
        X_test, y_test = self._create_windows(full_features_scaled, full_target_scaled)
        
        # Inverse transform y_test for evaluation
        y_test_original = self.target_scaler.inverse_transform(y_test.reshape(-1, 1))[:, 0]

        return X_train, y_train, X_test, y_test_original

    def _create_windows(self, features, target):
        X, y = [], []
        # Create sequences of length 'window_size' to predict the next value
        for i in range(self.window_size, len(features)):
            X.append(features[i-self.window_size:i, :])
            y.append(target[i, 0])
        return np.array(X), np.array(y)

    def inverse_transform_predictions(self, predictions):
        return self.target_scaler.inverse_transform(predictions.reshape(-1, 1))[:, 0]