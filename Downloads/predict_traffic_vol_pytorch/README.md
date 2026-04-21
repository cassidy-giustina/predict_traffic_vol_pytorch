# Traffic Volume Prediction with PyTorch (LSTM)

This project aims to predict the hourly traffic volume on an interstate highway in Minnesota, USA, using deep learning. It utilizes weather features, holidays, and temporal data to enhance prediction accuracy.

## Project Structure

- `notebook.ipynb`: Main Jupyter Notebook containing data loading, preprocessing, model definition, training, and evaluation.
- `train_scaled.csv`: Normalized training dataset.
- `test_scaled.csv`: Normalized test dataset.
- `traffic_enhanced.csv`: Original enhanced dataset (before splitting).

## Dataset Features

The model uses the following features to predict `traffic_volume`:
- **Meteorological**: Temperature (`temp`), Rain (`rain_1h`), Snow (`snow_1h`), and Clouds (`clouds_all`).
- **Temporal**: Hour of day, Day of week, Day of month, and Month.
- **Categorical**: US National holidays and textual weather descriptions (encoded).

## Model Architecture

The core of the system is a **Long Short-Term Memory (LSTM)** neural network built with PyTorch:
- **Input Size**: 66 features.
- **Hidden Layers**: 64 units across 2 LSTM layers.
- **Sequence Length**: 12 hours (predicts the next hour based on the previous 12).
- **Activation**: LeakyReLU.
- **Optimizer**: Adam (Learning rate: 0.0001).
- **Criterion**: Mean Squared Error (MSE).

## Workflow

1.  **Data Loading**: Loads the pre-normalized CSV files.
2.  **Sequence Creation**: Converts tabular data into temporal sequences (Sliding Window).
3.  **DataLoaders**: Uses PyTorch DataLoaders for batching (64) and shuffling.
4.  **Training**: Runs for 2 epochs to optimize the model parameters.
5.  **Evaluation**: Evaluates the model performance on the test set using MSE.

## How to Run

1.  Ensure you have `torch`, `pandas`, and `numpy` installed.
2.  Open `notebook.ipynb` in VS Code or Jupyter.
3.  Run all cells to train and evaluate the model.
