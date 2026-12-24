import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

cols = ["hour", "day", "month", "temp", "rain_1h"]

@st.cache_resource
def train():
    data = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")
    data["date_time"] = pd.to_datetime(data["date_time"])
    # kuch time do baar aaye hain
    data = data.drop_duplicates("date_time").sort_values("date_time")

    data["hour"] = data["date_time"].dt.hour
    data["day"] = data["date_time"].dt.dayofweek
    data["month"] = data["date_time"].dt.month
    data["temp"] = data["temp"] - 273.15  # kelvin se celsius

    # pehle 80% training, baaki testing
    n = int(len(data) * 0.8)
    model = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=1)
    model.fit(data[cols][:n], data["traffic_volume"][:n])
    pred = model.predict(data[cols][n:])
    error = mean_absolute_error(data["traffic_volume"][n:], pred)
    return data, model, error

st.title("Traffic Prediction")
data, model, error = train()
st.write("Model error:", round(error), "vehicles per hour")

st.write("Average traffic by hour")
st.bar_chart(data.groupby("hour")["traffic_volume"].mean())

date = st.date_input("Date")
hour = st.slider("Hour", 0, 23, 9)
temp = st.slider("Temperature (C)", -30, 40, 10)
rain = st.number_input("Rain (mm)", 0.0, 50.0, 0.0)

if st.button("Predict"):
    new = pd.DataFrame([[hour, date.weekday(), date.month, temp, rain]], columns=cols)
    st.success(f"Expected traffic: {round(model.predict(new)[0])} vehicles")
