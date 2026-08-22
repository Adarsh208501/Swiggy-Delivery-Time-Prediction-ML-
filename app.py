import streamlit as st
import requests
import matplotlib.pyplot as plt
import pandas as pd

st.set_page_config(
    page_title="Swiggy Delivery Time Predictor",
    page_icon="🛵",
    layout="wide"
)

# API Endpoint
API_URL = "http://127.0.0.1:8000/predict"

st.title("🛵 Swiggy Delivery Time Predictor")
st.markdown("""
Enter the details of the delivery below to get an estimated time of arrival. 
The underlying model uses these inputs to provide a prediction and a SHAP-based explanation of the most important factors.
""")

with st.sidebar:
    st.header("Delivery Details")
    
    st.subheader("Rider & Distance")
    age = st.slider("Rider Age", min_value=18, max_value=60, value=29)
    ratings = st.slider("Rider Rating", min_value=1.0, max_value=5.0, value=4.7, step=0.1)
    distance = st.number_input("Distance (km)", min_value=0.0, max_value=100.0, value=5.4)
    distance_type = st.selectbox("Distance Category", ["short", "medium", "long", "very_long"], index=1)
    pickup_time_minutes = st.number_input("Pickup Time (minutes)", min_value=0.0, max_value=120.0, value=8.0)
    
    st.subheader("Order Context")
    traffic = st.selectbox("Traffic Condition", ["low", "medium", "high", "jam"], index=1)
    weather = st.selectbox("Weather", ["sunny", "cloudy", "fog", "windy", "stormy", "sandstorms"], index=0)
    type_of_order = st.selectbox("Order Type", ["snack", "meal", "drinks", "buffet"], index=0)
    type_of_vehicle = st.selectbox("Vehicle Type", ["motorcycle", "scooter", "electric_scooter", "bicycle"], index=0)
    vehicle_condition = st.selectbox("Vehicle Condition (0=worst, 3=best)", [0, 1, 2, 3], index=2)
    multiple_deliveries = st.selectbox("Multiple Deliveries", [0.0, 1.0, 2.0, 3.0], index=0)
    
    st.subheader("Time & Location")
    city_name = st.text_input("City Code (e.g. BANG)", value="BANG", max_chars=10)
    city_type = st.selectbox("City Type", ["urban", "metropolitian", "semi-urban"], index=0)
    festival = st.selectbox("Is Festival?", ["yes", "no"], index=1)
    order_month = st.slider("Order Month", min_value=1, max_value=12, value=3)
    order_day_of_week = st.selectbox("Day of Week", ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"], index=5)
    is_weekend = st.selectbox("Is Weekend?", [0, 1], index=1)
    order_time_of_day = st.selectbox("Time of Day", ["after_midnight", "morning", "afternoon", "evening", "night"], index=3)
    
    submit = st.button("Predict Delivery Time", type="primary", use_container_width=True)

if submit:
    # Build payload
    payload = {
        "age": age,
        "ratings": ratings,
        "pickup_time_minutes": pickup_time_minutes,
        "distance": distance,
        "traffic": traffic,
        "distance_type": distance_type,
        "weather": weather,
        "type_of_order": type_of_order,
        "type_of_vehicle": type_of_vehicle,
        "festival": festival,
        "city_type": city_type,
        "city_name": city_name,
        "order_month": order_month,
        "order_day_of_week": order_day_of_week,
        "is_weekend": is_weekend,
        "order_time_of_day": order_time_of_day,
        "vehicle_condition": vehicle_condition,
        "multiple_deliveries": multiple_deliveries
    }
    
    with st.spinner("Analyzing delivery features..."):
        try:
            response = requests.post(API_URL, json=payload, timeout=120)
            
            if response.status_code == 200:
                data = response.json()
                pred_minutes = data.get("predicted_delivery_time_minutes")
                model_name = data.get("model_name")
                top_features = data.get("top_features", [])
                
                # Display Results
                st.success(f"Prediction successful using **{model_name}** model")
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.metric(label="Estimated Delivery Time", value=f"{pred_minutes:.1f} mins")
                    st.info("This is the time from order placement to delivery.")
                
                with col2:
                    if top_features:
                        st.subheader("What influenced this prediction?")
                        
                        # Prepare data for plotting
                        df_shap = pd.DataFrame(top_features)
                        # Sort by absolute SHAP value for display
                        df_shap['abs_val'] = df_shap['shap_value'].abs()
                        df_shap = df_shap.sort_values(by='abs_val', ascending=True) # Ascending for horizontal bar chart
                        
                        # Plot
                        fig, ax = plt.subplots(figsize=(8, max(4, len(df_shap)*0.4)))
                        colors = ['#c0392b' if val > 0 else '#2e86c1' for val in df_shap['shap_value']]
                        
                        ax.barh(df_shap['feature'], df_shap['shap_value'], color=colors)
                        ax.axvline(0, color='#333333', linestyle='--', linewidth=1)
                        ax.set_xlabel("Impact on delivery time (minutes)", fontsize=10)
                        ax.spines[['top', 'right']].set_visible(False)
                        
                        st.pyplot(fig)
                        plt.close(fig)
                        st.caption("🔴 Red bars increase delivery time, 🔵 Blue bars decrease it.")
                    else:
                        st.warning("No explanation data available.")
                        
            else:
                st.error(f"Error from API ({response.status_code}): {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the backend API. Please ensure the FastAPI server is running on port 8000.")
