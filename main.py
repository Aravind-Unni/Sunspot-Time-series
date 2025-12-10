
import os
from sklearn.metrics import r2_score
from src.Data_loader import SunspotDataLoader
from src.models import build_model
from src.utils import plot_predictions

# Configuration
DATA_FILE = 'C:\sunspot_prediction\Data\Sunspots.csv'
WINDOW_SIZE = 50
EPOCHS = 10
BATCH_SIZE = 32
MODEL_TYPES = ['SimpleRNN', 'LSTM', 'GRU']

def main():
    if not os.path.exists(DATA_FILE):
        print(f"Error: Dataset not found at {DATA_FILE}. Please download it and place it in the 'data' folder.")
        return

    print("Loading and preprocessing data...")
    loader = SunspotDataLoader(DATA_FILE, WINDOW_SIZE)
    features, target = loader.load_and_preprocess()
    X_train, y_train, X_test, y_test_original = loader.prepare_data(features, target)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    input_shape = (X_train.shape[1], X_train.shape[2])
    predictions = {}

    for model_name in MODEL_TYPES:
        print(f"\n--- Training {model_name} ---")
        model = build_model(model_name, input_shape)
        
        model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
        
        # Predict
        pred_scaled = model.predict(X_test)
        pred_original = loader.inverse_transform_predictions(pred_scaled)
        predictions[model_name] = pred_original
        
        # Calculate Accuracy (R2 Score)
        r2 = r2_score(y_test_original, pred_original)
        print(f"{model_name} Test Accuracy (R2 Score): {r2 * 100:.2f}%")

    print("\nPlotting results...")
    plot_predictions(y_test_original, predictions)

if __name__ == "__main__":
    main()