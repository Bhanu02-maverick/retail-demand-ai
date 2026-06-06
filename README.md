# Retail Demand Forecasting AI 🚀

An end-to-end predictive deep learning application designed to forecast commercial product demand using historical retail transaction data. This project bridges the gap between complex sequential modeling and interactive user deployment by combining advanced recurrent neural networks with a clean web interface.

---

## 📌 Project Overview
Accurate demand forecasting is a critical component of supply chain optimization, inventory management, and cost reduction. This project utilizes historical sales data to extract time-series features and predict future demand cycles. 

By building and comparing two distinct deep learning architectures (**LSTM** and **GRU**), the system models complex, non-linear patterns and seasonal spikes inherent in retail environments.

## 🛠️ Tech Stack & Architecture

- **Language:** Python 3.x
- **Deep Learning Framework:** TensorFlow / Keras 
- **Data Engineering:** Pandas, NumPy, Scikit-Learn (MinMax Scaling, Feature Extraction)
- **Deployment & UI:** Streamlit Cloud
- **Dataset:** Kaggle Sample Superstore Dataset (Time-series data covering retail transactions, categories, and regions)

---

## 🧠 Model Design & Data Pipeline

1. **Feature Engineering & Preprocessing:** - Handled missing data, aggregated transactions chronologically into uniform time intervals (e.g., daily/weekly sales).
   - Applied sequential windowing techniques to transform static historical rows into sliding windows suitable for supervised sequential learning.
   - Utilized `MinMaxScaler` to normalize data ranges for stable neural network gradient descent.

2. **Architectures Evaluated:**
   - **Long Short-Term Memory (LSTM):** Selected for its ability to capture long-term seasonal dependencies and mitigate the vanishing gradient problem across extended timelines.
   - **Gated Recurrent Unit (GRU):** Implemented as a more computationally efficient alternative to evaluate speed-to-accuracy trade-offs against LSTM.

---

## 📊 Streamlit Web Dashboard Features

The predictive backend is integrated directly into a live **Streamlit dashboard**, allowing users to:
- **Visualize Historical Trends:** Interact with clean line charts analyzing past sales across different product segments and regions.
- **Generate Real-Time Forecasts:** Trigger the trained LSTM/GRU models to output future demand trends dynamically.
- **Compare Models:** View evaluation metrics side-by-side to understand accuracy trade-offs.

---

## 📈 Evaluation & Insights
The models were evaluated using standard regression and time-series metrics:
- **Mean Absolute Error (MAE)**
- **Root Mean Squared Error (RMSE)**

*(Optional: Add a sentence here comparing your results, e.g., "The GRU model demonstrated faster training convergence, while the LSTM model achieved a lower RMSE on localized holiday demand surges.")*

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone [https://github.com/Bhanu02-maverick/retail-demand-ai.git](https://github.com/Bhanu02-maverick/retail-demand-ai.git)
cd retail-demand-ai
