import matplotlib.pyplot as plt
import os

def plot_predictions(y_actual, predictions_dict, save_path="results.png"):
    plt.figure(figsize=(15, 6))
    
    plt.plot(y_actual, color='red', label='Actual Sunspot Counts')
    
    colors = {'SimpleRNN': 'blue', 'LSTM': 'green', 'GRU': 'orange'}
    styles = {'SimpleRNN': 'dashed', 'LSTM': 'dotted', 'GRU': 'dashdot'}
    
    for model_name, preds in predictions_dict.items():
        plt.plot(preds, color=colors.get(model_name, 'black'), 
                 linestyle=styles.get(model_name, '-'), label=f'{model_name} Predictions')
    
    plt.title('Sunspot Count Prediction Comparison')
    plt.xlabel('Time (Test Samples)')
    plt.ylabel('Sunspot Counts')
    plt.legend()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    plt.show()