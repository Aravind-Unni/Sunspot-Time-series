# Sunspot Prediction with Deep Learning

This project predicts daily sunspot counts using three different Recurrent Neural Network architectures: **SimpleRNN**, **LSTM**, and **GRU**.

## Project Structure

- `data/`: Contains the dataset (not included in repo, see instructions).
- `src/`: Source code modules.
  - `data_loader.py`: Preprocessing, scaling, and windowing.
  - `models.py`: Model definitions (RNN, LSTM, GRU).
  - `utils.py`: Visualization utilities.
- `main.py`: Main execution script.

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/sunspot-prediction.git](https://github.com/your-username/sunspot-prediction.git)
   cd sunspot-prediction