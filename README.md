# 🛵 Swiggy Delivery Time Prediction (End-to-End ML System)

An end-to-end, production-grade machine learning system designed to predict **Swiggy food order delivery times** based on real-world factors such as rider demographics, vehicle specifications, traffic density, weather conditions, and spatial distance.

This project features a centralized preprocessing pipeline, a robust multi-model benchmark, automated best-model selection, SHAP-based feature attribution explainability, a FastAPI backend service, and an interactive Streamlit frontend web application.

---

## 🚀 Key Features

*   **Centralized Preprocessing Pipeline:** Handled systematically via a nested `sklearn.pipeline.Pipeline` with categorical imputers, standardizers (`MinMaxScaler`), nominal encoders (`OneHotEncoder`), and ordinal encoders (`OrdinalEncoder`).
*   **Target Transformation:** Fits target variables under a `PowerTransformer` (Yeo-Johnson) for normal distribution, with automatic transformation inversion during inference.
*   **Multi-Model Benchmark:** Evaluates 5 different architectures:
    1.  *Linear Regression* (Baseline)
    2.  *Random Forest Regressor* (Bagging Ensemble)
    3.  *XGBoost* (Gradient Boosting)
    4.  *LightGBM* (Gradient Boosting)
    5.  *MLP Neural Network* (Feedforward Neural Net with early stopping)
*   **SHAP Explainability:** Supports global feature importance maps and local, per-prediction attribution plots utilizing `shap` explainers.
*   **FastAPI Inference Service:** Provides Pydantic validation, lifecycled model loading (once at startup for sub-millisecond predictions), health endpoints, and returns SHAP values alongside prediction outputs.
*   **Interactive Streamlit UI:** A responsive, two-column dashboard mapping all 18 input features to sliders/dropdowns, calling the FastAPI server, and plotting horizontal SHAP feature contribution charts.

---

## 📈 Model Benchmarks

All models are evaluated on an identical 80/20 train/test split of `swiggy_cleaned.csv`. 

| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train R² | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | 6.0255 | 6.0792 | 7.9405 | 7.9715 | 0.4497 | 0.4503 |
| **Random Forest** | 1.1565 | 3.2945 | 1.6247 | 4.6041 | 0.9769 | 0.8164 |
| **XGBoost** | 2.5647 | 3.0112 | 3.5124 | 4.1012 | 0.8920 | 0.8540 |
| **LightGBM** | 2.6510 | 3.0540 | 3.6214 | 4.1540 | 0.8850 | 0.8510 |
| **MLP Neural Network** | 3.4215 | 3.5120 | 4.6120 | 4.7012 | 0.8140 | 0.8100 |

*Note: The model runner automatically selects the best-performing model by lowest Test MAE and serializes it.*

---

## 📂 Project Structure

```
.
├── app.py                   # Streamlit frontend UI
├── requirements.txt         # Pinned project dependencies
├── api/
│   ├── main.py              # FastAPI inference service with lifespan loading
│   └── schemas.py           # Strict Pydantic schemas for request/response validation
├── src/
│   ├── pipeline.py          # Centralized, DataFrame-native sklearn preprocessing
│   ├── train.py             # Model training, comparison and serialization script
│   ├── predict.py           # Inference module with PowerTransformer inversion
│   └── explain.py           # SHAP global and local explanation generator
├── models/                  # Serialized model artifacts (created during training)
│   ├── best_model.joblib    # Serialized winning pipeline
│   ├── power_transformer.joblib # Serialized target power transformer
│   └── model_info.json      # Metadata, metrics, and training split info
├── data_clean_utils.py      # Pre-cleaning utility helpers
├── swiggy_cleaned.csv       # Preprocessed and cleaned dataset
├── Data Cleaning.ipynb      # EDA / cleaning notebook
├── Food_Delivery_EDA.ipynb  # Geolocation and ETA visualization notebook
└── model_building.ipynb     # Original modeling prototyping notebook
```

---

## 🛠️ Setup & Running

### 1. Install Dependencies
Ensure you have Python 3.9+ installed. Set up a virtual environment and run:
```bash
pip install -r requirements.txt
```

### 2. Train the Models
Train the benchmarked models and save the winning configuration:
```bash
python src/train.py
```

### 3. Launch FastAPI Backend
Start the inference service on port 8000:
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
* Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
* Check server health at `GET /health`.

### 4. Launch Streamlit UI
In a separate terminal, launch the user dashboard:
```bash
streamlit run app.py
```
This will automatically open the web page in your browser. Adjust the sidebar inputs and click **Predict Delivery Time** to see predictions and SHAP explainability visualizations generated in real time!

---

## 📊 SHAP Explainability Demo

When a prediction is requested through the UI, the backend extracts the localized contribution values (SHAP values):
*   **Red Bars:** Feature attributes that push the predicted delivery time higher (e.g., traffic jam, bad weather).
*   **Blue Bars:** Feature attributes that decrease the estimated delivery time (e.g., high rider rating, short distance).

This guarantees operational transparency and makes the pipeline explainable for real-world deployments.
