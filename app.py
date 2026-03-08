# %% [code]
# [CELL 3] STREAMLIT APP (GRAPHS ON FORECAST)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, mean_absolute_error
from model_utils import prepare_data, build_model, recursive_predict
import math

st.set_page_config(page_title="Small Retail AI Forecaster", page_icon="🏪", layout="wide")
st.title("🏪 Democratized AI Demand Forecasting")
st.markdown("Low-Resource Deep Learning Framework for Small Retailers")

# --- SMART DATA LOADING & DOWNSCALING ---
@st.cache_data
def load_data():
    df = pd.read_csv('SampleSuperstore.csv', encoding='latin-1')

    if 'Order Date' not in df.columns:
        start_date = pd.to_datetime('2020-01-01')
        end_date = pd.to_datetime('2023-12-31')
        days_between = (end_date - start_date).days
        np.random.seed(42)
        random_days = np.random.randint(0, days_between, size=len(df))
        df['Order Date'] = start_date + pd.to_timedelta(random_days, unit='d')
    else:
        df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')

    df = df.dropna(subset=['Order Date'])
    df['Month'] = df['Order Date'].dt.month_name()
    return df

try:
    df_raw = load_data()
except Exception as e:
    st.error(f"⚠️ Error loading data: {e}")
    st.stop()

# --- SIDEBAR ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3050/3050116.png", width=100)

st.sidebar.header("🏪 Business Scale")
business_mode = st.sidebar.radio("Environment", ["Small Retailer Mode", "Enterprise Mode"])

if business_mode == "Small Retailer Mode":
    df = df_raw.copy()
    df['Sales'] = df['Sales'] / 50
    df['Profit'] = df['Profit'] / 50
else:
    df = df_raw.copy()

st.sidebar.header("1. Forecasting Target")
categories = sorted(df['Category'].unique())
regions = sorted(df['Region'].unique())
selected_category = st.sidebar.selectbox("Select Category", categories)
selected_region = st.sidebar.selectbox("Select Region", regions)

st.sidebar.header("2. AI Settings")
model_type = st.sidebar.radio("Model Architecture", ["GRU (Faster)", "LSTM (Standard)"])
seq_length = st.sidebar.slider("Look-back Window", 14, 60, 30)
epochs = st.sidebar.slider("Training Epochs", 5, 50, 10)

st.sidebar.header("3. Inventory Rules")
lead_time = st.sidebar.number_input("Lead Time (Days)", 1, 30, 3)
service_level = st.sidebar.selectbox("Service Level", [0.90, 0.95, 0.99], index=0)
z_values = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}

# --- MAIN DASHBOARD ---
if st.button("🚀 Analyze Data & Run AI Forecast", use_container_width=True):
    with st.spinner(f"Processing data and training {model_type} model..."):
        try:
            filtered_df = df[(df['Category'] == selected_category) & (df['Region'] == selected_region)].copy()

            if filtered_df.empty:
                st.warning("No data found for this Category and Region combination.")
                st.stop()

            clean_model_type = model_type.split(" ")[0]
            X_train, y_train, X_test, y_test, scaler, daily_data = prepare_data(
                df, selected_category, selected_region, seq_length
            )

            if len(X_train) == 0:
                st.warning("Not enough continuous data. Try another filter.")
                st.stop()

            model = build_model(clean_model_type, (seq_length, 1))
            model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)

            y_pred = scaler.inverse_transform(model.predict(X_test))
            y_actual = scaler.inverse_transform(y_test)

            rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
            mae = mean_absolute_error(y_actual, y_pred)

            future_days = 14
            last_seq = X_test[-1].reshape(1, seq_length, 1)
            future_pred = scaler.inverse_transform(recursive_predict(model, last_seq, future_days))

            z = z_values[service_level]
            safety_stock = z * rmse * np.sqrt(lead_time)
            future_mean = max(0, future_pred.mean())
            reorder_point = (future_mean * lead_time) + safety_stock

            st.success(f"✅ AI Analysis Complete for {selected_category} in {selected_region}!")

            # --- RENDER DASHBOARD RESULTS ---
            st.subheader("Key Inventory Metrics (In Units)")

            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("RMSE (Max Penalty)", f"{rmse:.1f} items")
            r2.metric("MAE (True Avg Error)", f"{mae:.1f} items")
            r3.metric("Predicted Daily Demand", f"{int(future_mean)} units")
            r4.metric("Required Safety Stock", f"{math.ceil(safety_stock)} units")
            r5.metric("Dynamic Reorder Point", f"{math.ceil(reorder_point)} units")

            st.subheader(f"Deep Learning Forecast & Visual Analytics")

            # GRAPH 1: AI Forecast Line Chart (Using Quantity!)
            fig_forecast = go.Figure()
            hist = daily_data.tail(90)
            fig_forecast.add_trace(go.Scatter(x=hist['Order Date'], y=hist['Quantity'], name="Historical Actuals (Units)", line=dict(color='#1f77b4', width=2)))

            future_dates = pd.date_range(hist['Order Date'].max() + pd.Timedelta(days=1), periods=future_days)
            clean_pred = [max(0, p[0]) for p in future_pred]
            fig_forecast.add_trace(go.Scatter(x=future_dates, y=clean_pred, name=f"{clean_model_type} 14-Day Forecast", line=dict(color='#ff7f0e', dash='dot', width=3)))

            fig_forecast.update_layout(title="1. AI Demand Forecast (Next 14 Days)", xaxis_title="Date", yaxis_title="Units Sold", height=400)
            st.plotly_chart(fig_forecast, use_container_width=True)

            c1, c2 = st.columns(2)

            with c1:
                # GRAPH 2: Revenue Pie Chart (Using Sales/Dollars)
                sub_sales = filtered_df.groupby('Sub-Category')['Sales'].sum().reset_index()
                fig_pie = px.pie(sub_sales, values='Sales', names='Sub-Category', title=f"2. Revenue Breakdown ({selected_category})", hole=0.3)
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                # GRAPH 3: Seasonality (Using Sales/Dollars)
                monthly_sales = filtered_df.groupby('Month')['Sales'].mean().reindex(['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']).reset_index()
                fig_season = px.line(monthly_sales, x='Month', y='Sales', markers=True, title=f"3. Monthly Seasonality Trend ($)")
                st.plotly_chart(fig_season, use_container_width=True)

            c3, c4 = st.columns(2)

            with c3:
                # GRAPH 4: Average Demand by Day of the Week (Using Quantity!)
                daily_data['Day of Week'] = daily_data['Order Date'].dt.day_name()
                day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

                day_avg = daily_data.groupby('Day of Week')['Quantity'].mean().reindex(day_order).reset_index()

                fig_day = px.bar(day_avg, x='Day of Week', y='Quantity',
                                 title="4. Average Demand by Day of the Week",
                                 text_auto='.1f',
                                 color='Quantity',
                                 color_continuous_scale='Greens')

                fig_day.update_layout(xaxis_title="", yaxis_title="Average Units Sold", showlegend=False)
                st.plotly_chart(fig_day, use_container_width=True)

            with c4:
                # GRAPH 5: Profitability (Using Sales and Profit)
                fig_scatter = px.scatter(filtered_df, x='Sales', y='Profit', color='Sub-Category', title="5. Profitability Matrix (Sales vs Profit)", opacity=0.7)
                st.plotly_chart(fig_scatter, use_container_width=True)

        except Exception as e:
            st.error(f"An error occurred: {e}")
else:
    st.info("👈 Set your parameters in the sidebar and click 'Analyze Data & Run AI Forecast' to generate your custom dashboard.")