import numpy as np


def calculate_rmse(ground_truth, predicted):
    """
    Root Mean Squared Error (RMSE)
    Measures the average magnitude of the error. Lower is better.
    """
    # Ensure inputs are numpy arrays
    y_true = np.array(ground_truth)
    y_pred = np.array(predicted)

    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_abs_rel(ground_truth, predicted):
    """
    Absolute Relative Error (Abs Rel)
    Measures the error relative to the true distance. Lower is better.
    """
    y_true = np.array(ground_truth)
    y_pred = np.array(predicted)

    # Avoid division by zero by adding a tiny epsilon
    epsilon = 1e-8
    return np.mean(np.abs(y_true - y_pred) / (y_true + epsilon))


# Quick test to ensure the math works
if __name__ == "__main__":
    # Example: Real distance is 2.0m, AI predicted 2.15m
    truth = [2.0]
    pred = [2.15]
    print(f"Test RMSE: {calculate_rmse(truth, pred):.4f} meters")
    print(f"Test Abs Rel: {calculate_abs_rel(truth, pred):.4f}")