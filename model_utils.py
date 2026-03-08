# [CELL 2] MODEL UTILITIES
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def prepare_data(df, category, region, seq_length=60):
    df['Order Date'] = pd.to_datetime(df['Order Date'])

    # 1. Filter data
    filtered_data = df[(df['Category'] == category) & (df['Region'] == region)].copy()

    # 2. Aggregate by QUANTITY (units sold per day)
    daily_sales = filtered_data.groupby('Order Date')['Quantity'].sum().reset_index()
    daily_sales = daily_sales.sort_values('Order Date')

    # 3. Fill missing dates with 0 units sold
    idx = pd.date_range(daily_sales['Order Date'].min(), daily_sales['Order Date'].max())
    daily_sales = daily_sales.set_index('Order Date').reindex(idx, fill_value=0).reset_index()
    daily_sales.columns = ['Order Date', 'Quantity']

    # 4. Extract target variable
    sales_data = daily_sales[['Quantity']].values.astype(float)

    # 5. Scale data between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    sales_scaled = scaler.fit_transform(sales_data)

    # 6. Create sequences and split Train/Test (80/20)
    X, y = create_sequences(sales_scaled, seq_length)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    return X_train, y_train, X_test, y_test, scaler, daily_sales

def build_model(model_type, input_shape):
    model = Sequential()
    if model_type == 'LSTM':
        model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
        model.add(LSTM(32))
    else:
        model.add(GRU(64, return_sequences=True, input_shape=input_shape))
        model.add(GRU(32))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def recursive_predict(model, last_sequence, n_days):
    predictions = []
    curr_seq = last_sequence.copy()

    for _ in range(n_days):
        next_val = model.predict(curr_seq, verbose=0)
        predictions.append(next_val)
        next_val_reshaped = next_val.reshape(1, 1, 1)
        curr_seq = np.append(curr_seq[:, 1:, :], next_val_reshaped, axis=1)

    return np.array(predictions).reshape(-1, 1)