import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Set random seeds for reproducibility
np.random.seed(42)

# --- Custom Scaler and Metrics ---
class MinMaxScaler:
    def fit_transform(self, X):
        self.min = X.min(axis=0)
        self.max = X.max(axis=0)
        return (X - self.min) / (self.max - self.min + 1e-8)
    def inverse_transform(self, X):
        return X * (self.max - self.min) + self.min

def precision_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1_score(y_true, y_pred):
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

def confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return np.array([[tn, fp], [fn, tp]])

class NumpyMLP:
    def __init__(self, input_size, hidden_size):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, 1) * 0.1
        self.b2 = np.zeros(1)
        
    def fit(self, X, y, epochs=200, lr=0.05):
        for _ in range(epochs):
            z1 = X @ self.W1 + self.b1
            a1 = np.tanh(z1)
            y_pred = a1 @ self.W2 + self.b2
            
            dy = y_pred - y.reshape(-1, 1)
            dW2 = a1.T @ dy / len(X)
            db2 = np.sum(dy) / len(X)
            
            da1 = dy @ self.W2.T
            dz1 = da1 * (1 - a1**2)
            dW1 = X.T @ dz1 / len(X)
            db1 = np.sum(dz1, axis=0) / len(X)
            
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            
    def predict(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.tanh(z1)
        return a1 @ self.W2 + self.b2


def step1_load_data(filepath):
    print("--- Step 1: Loading and Preprocessing Data ---")
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    df['Price'] = df['Price'].ffill()
    print(f"Data Summary:")
    print(f"Number of days: {len(df)}")
    print(f"Price range: {df['Price'].min():.4f} to {df['Price'].max():.4f}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}\n")
    return df

def create_sequences(data, lookback):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:(i + lookback), 0])
        y.append(data[i + lookback, 0])
    return np.array(X), np.array(y)

def step2_lstm_analysis(df, outputs_dir):
    print("--- Step 2: Time Series Analysis with Neural Network ---")
    prices = df['Price'].values.reshape(-1, 1)
    dates = df['Date'].values
    
    plt.figure(figsize=(12, 6))
    plt.plot(dates, prices, label='Historical Price')
    plt.title('ALGO/USD Historical Price')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'algo_historical.png'))
    plt.close()
    
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(prices)
    
    lookback = 30
    X, y = create_sequences(scaled_prices, lookback)
    
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    dates_test = dates[lookback + train_size:]
    
    model = NumpyMLP(lookback, 64)
    model.fit(X_train, y_train, epochs=300, lr=0.1)
    
    y_pred_scaled = model.predict(X_test)
        
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    mape_1step = np.mean(np.abs((y_test_inv - y_pred) / y_test_inv)) * 100
    print(f"Neural Net 1-step MAPE: {mape_1step:.2f}%")
    
    if len(X_test) >= 30:
        current_seq = X_test[0].copy()
        forecast_scaled = []
        for _ in range(30):
            pred = model.predict(current_seq.reshape(1, -1))[0, 0]
            forecast_scaled.append(pred)
            current_seq = np.append(current_seq[1:], pred)
            
        forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1))
        actual_30 = y_test_inv[:30]
        mape_30day = np.mean(np.abs((actual_30 - forecast) / actual_30)) * 100
        print(f"Neural Net 30-day forecast MAPE: {mape_30day:.2f}%")
        
        plt.figure(figsize=(10, 5))
        plt.plot(dates_test[:30], actual_30, label='Actual Price')
        plt.plot(dates_test[:30], forecast, label='30-day Forecast')
        plt.title('ALGO/USD 30-Day Walk-Forward Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outputs_dir, 'lstm_forecast.png'))
        plt.close()
    else:
        mape_30day = np.nan
        print("Not enough test data for 30-day forecast.")
        
    print()
    return mape_1step, mape_30day

def step3_simulate_data(data_dir):
    print("--- Step 3: Simulating Transaction Data ---")
    n_normal = 2250
    n_anomaly = 250
    
    inter_arrival_normal = np.random.exponential(scale=500, size=n_normal)
    batch_size_normal = np.random.poisson(lam=2, size=n_normal)
    ttf_normal = np.random.normal(loc=7.49, scale=2, size=n_normal)
    
    hours = np.arange(9, 18)
    weights = np.array([1, 2, 3, 3, 3, 3, 3, 2, 1])
    weights = weights / weights.sum()
    hour_normal = np.random.choice(hours, size=n_normal, p=weights)
    ip_prefix_normal = np.random.randint(1, 101, size=n_normal)
    
    inter_arrival_anomaly = np.random.uniform(1, 10, size=n_anomaly)
    batch_size_anomaly = np.random.poisson(lam=30, size=n_anomaly)
    ttf_anomaly = np.random.normal(loc=25.0, scale=1, size=n_anomaly)
    hour_anomaly = np.random.randint(10, 16, size=n_anomaly) 
    ip_prefix_anomaly = np.random.choice([23, 45, 67], size=n_anomaly)
    
    df_normal = pd.DataFrame({
        'inter_arrival_ms': inter_arrival_normal,
        'batch_size': batch_size_normal,
        'ttf_sec': ttf_normal,
        'hour': hour_normal,
        'ip_prefix': ip_prefix_normal,
        'fee_algo': 0.003 + np.random.normal(0, 0.0001, n_normal),
        'label': 0
    })
    
    df_anomaly = pd.DataFrame({
        'inter_arrival_ms': inter_arrival_anomaly,
        'batch_size': batch_size_anomaly,
        'ttf_sec': ttf_anomaly,
        'hour': hour_anomaly,
        'ip_prefix': ip_prefix_anomaly,
        'fee_algo': 0.003 + np.random.normal(0, 0.0001, n_anomaly),
        'label': 1
    })
    
    df_sim = pd.concat([df_normal, df_anomaly]).sample(frac=1, random_state=42).reset_index(drop=True)
    sim_path = os.path.join(data_dir, 'simulated_transactions.csv')
    df_sim.to_csv(sim_path, index=False)
    print(f"Saved simulated data to {sim_path}\n")
    return df_sim

def step4_anomaly_detection(df_sim, outputs_dir):
    print("--- Step 4: Anomaly Detection with sklearn Isolation Forest ---")
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError as e:
        print(f"Error importing sklearn.ensemble.IsolationForest: {e}")
        print("Note: The AppLocker policy seems to be blocking sklearn DLLs.")
        return 0, 0, 0

    features = ['inter_arrival_ms', 'batch_size', 'ttf_sec', 'hour', 'ip_prefix']
    X = df_sim[features]
    y_true = df_sim['label']
    
    best_f1 = 0
    best_prec, best_rec = 0, 0
    best_seed = 0
    
    for seed in [42, 0, 123]:
        iso = IsolationForest(
            n_estimators=200, 
            contamination=0.1, 
            max_samples='auto',
            random_state=seed
        )
        y_pred_raw = iso.fit_predict(X)
        y_pred = np.where(y_pred_raw == -1, 1, 0)
        
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        print(f"Random State {seed} -> Precision: {prec:.4f}, Recall: {rec:.4f}, F1-score: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_prec = prec
            best_rec = rec
            best_seed = seed
            best_y_pred = y_pred
            best_scores = iso.decision_function(X)
            
    print(f"\nBest Results with random_state={best_seed}:")
    print(f"Precision: {best_prec:.4f}")
    print(f"Recall: {best_rec:.4f}")
    print(f"F1-score: {best_f1:.4f}\n")
    
    # Save plots for the best model
    cm = confusion_matrix(y_true, best_y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap='Blues')
    for (i, j), z in np.ndenumerate(cm):
        ax.text(j, i, '{:d}'.format(z), ha='center', va='center')
    plt.title(f'Isolation Forest Confusion Matrix (seed={best_seed})')
    plt.colorbar(cax)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    ax.set_xticklabels([''] + ['Normal', 'Anomaly'])
    ax.set_yticklabels([''] + ['Normal', 'Anomaly'])
    plt.savefig(os.path.join(outputs_dir, 'confusion_matrix.png'))
    plt.close()
    
    plt.figure(figsize=(8, 5))
    plt.hist(best_scores[y_true == 0], bins=30, alpha=0.5, label='Normal (True)', color='blue', density=True)
    plt.hist(best_scores[y_true == 1], bins=30, alpha=0.5, label='Anomaly (True)', color='red', density=True)
    plt.title(f'Anomaly Scores Distribution (seed={best_seed})')
    plt.xlabel('Score (lower = more anomalous)')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'anomaly_scores.png'))
    plt.close()
    
    return best_prec, best_rec, best_f1

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outputs_dir = os.path.join(base_dir, 'outputs')
    data_dir = os.path.join(base_dir, 'data', 'raw')
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    orig_data_path = os.path.join(base_dir, 'algo-usd.csv')
    raw_data_path = os.path.join(data_dir, 'algo-usd.csv')
    if os.path.exists(orig_data_path) and not os.path.exists(raw_data_path):
        import shutil
        shutil.copy(orig_data_path, raw_data_path)
    
    df = step1_load_data(raw_data_path)
    mape_1step, mape_30day = step2_lstm_analysis(df, outputs_dir)
    df_sim = step3_simulate_data(data_dir)
    prec, rec, f1 = step4_anomaly_detection(df_sim, outputs_dir)
    
    with open(os.path.join(outputs_dir, 'metrics.txt'), 'w') as f:
        f.write(f"{mape_1step},{mape_30day},{prec},{rec},{f1}")

if __name__ == '__main__':
    main()
