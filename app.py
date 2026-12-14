import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Dream Home Price Studio", page_icon="🏡", layout="wide",
                   initial_sidebar_state="collapsed")

MODEL_PATH = Path(__file__).with_name("house_price_model.joblib")
CITIES = {"LA": (34.05, -118.24), "SF": (37.77, -122.42), "SD": (32.72, -117.16)}

# Ranges seen in the training data (sliders stay inside them, so predictions stay trustworthy)
R = {"MedInc": (1.5, 10.0), "HouseAge": (1, 52), "AveRooms": (3.5, 9.0), "AveOccup": (1.5, 4.5),
     "Latitude": (32.5, 38.9), "Longitude": (-124.3, -114.1)}
P_MIN, P_MAX, P_AVG = 172_094, 1_095_029, 640_375
PLACES = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42), "San Diego": (32.72, -117.16),
          "Sacramento": (38.58, -121.49), "Fresno": (36.74, -119.79), "Custom pin": None}

st.markdown("""<style>
#MainMenu, footer, header {visibility:hidden;}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none;}
.stApp {background: radial-gradient(circle at 15% 10%, #2b1b5e 0%, #12122b 45%, #0a0a18 100%); color:#f1f1ff;}
.block-container {padding-top:1.5rem; max-width:1250px;}
.hero {text-align:center; padding:10px 0 4px;}
.hero h1 {font-size:3rem; margin:0; background:linear-gradient(90deg,#ff7eb3,#ffd166,#7afcff,#ff7eb3);
  background-size:300% auto; -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  animation:shine 6s linear infinite;}
.hero p {color:#b9b9e0; font-size:1.05rem; margin-top:4px;}
.float {display:inline-block; animation:bob 3s ease-in-out infinite;}
@keyframes shine {to {background-position:300% center;}}
@keyframes bob {50% {transform:translateY(-8px);}}
.step {font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.8rem; color:#7afcff; margin:6px 0 2px;}
.result {border-radius:22px; padding:26px 22px; text-align:center; color:white;
  background:linear-gradient(135deg,#7f5af0,#ff6bb5 60%,#ffb86b); box-shadow:0 18px 50px rgba(255,107,181,.35);}
.result .tier {font-size:1.15rem; opacity:.95;}
.result .price {font-size:3.4rem; font-weight:800; line-height:1.1; margin:6px 0;}
.result .delta {font-size:1rem; background:rgba(0,0,0,.22); display:inline-block; padding:4px 14px; border-radius:99px;}
.meter {margin:22px 0 6px; position:relative; height:14px; border-radius:99px;
  background:linear-gradient(90deg,#3ddc97,#ffd166,#ff6b6b);}
.pin {position:absolute; top:-9px; width:30px; height:30px; margin-left:-15px; text-align:center; font-size:24px;}
.scale {display:flex; justify-content:space-between; color:#9a9ac8; font-size:.8rem;}
.chip {display:inline-block; margin:4px 6px 0 0; padding:5px 12px; border-radius:99px;
  background:rgba(122,252,255,.12); border:1px solid rgba(122,252,255,.35); font-size:.85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def add_features(data):
    out = data.copy()
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    for name, (lat, lon) in CITIES.items():
        out[f"Dist_{name}"] = np.hypot(out["Latitude"] - lat, out["Longitude"] - lon)
    out["MinCityDist"] = out[[f"Dist_{n}" for n in CITIES]].min(axis=1)
    return out


st.markdown('<div class="hero"><h1><span class="float">🏡</span> Dream Home Price Studio</h1>'
            '<p>Shape your home with the controls below and watch its estimated price update live.</p></div>',
            unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The trained model file `house_price_model.joblib` was not found.")
    st.markdown("Run all cells of `House_Price_Prediction.ipynb`, then put the generated "
                "`house_price_model.joblib` in the same folder as `app.py`.")
    st.stop()

bundle = load_model(MODEL_PATH)
model, use_eng, cols = bundle["model"], bundle["use_engineered"], bundle["columns"]


def predict(df):
    df = add_features(df) if use_eng else df
    return model.predict(df.reindex(columns=cols))


left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown('<div class="step">Step 1 · Neighbourhood</div>', unsafe_allow_html=True)
    inc = st.slider("💰 Neighbourhood income (× $10,000)", *R["MedInc"], 6.0, 0.1,
                    help="Median income of the area. This is the biggest price driver in your data.")
    st.markdown('<div class="step">Step 2 · The house</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    age = c1.slider("🕰️ House age (years)", *R["HouseAge"], 25)
    rooms = c2.slider("🛋️ Avg. rooms", *R["AveRooms"], 6.0, 0.1)
    occ = c3.slider("👨‍👩‍👧 Avg. occupants", *R["AveOccup"], 3.0, 0.1)
    st.markdown('<div class="step">Step 3 · Location</div>', unsafe_allow_html=True)
    place = st.radio("Pick a spot", list(PLACES), horizontal=True, label_visibility="collapsed")
    if PLACES[place]:
        lat, lon = PLACES[place]
    else:
        m1, m2 = st.columns(2)
        lat = m1.slider("📍 Latitude", *R["Latitude"], 35.0, 0.01)
        lon = m2.slider("📍 Longitude", *R["Longitude"], -119.0, 0.01)
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), height=230)

row = pd.DataFrame([{"MedInc": inc, "HouseAge": age, "AveRooms": rooms,
                     "AveOccup": occ, "Latitude": lat, "Longitude": lon}])
price = float(predict(row)[0])
diff = price - P_AVG
tier = ("🌱 Cozy Starter Home" if price < 462_000 else "🏠 Comfortable Family Nest" if price < 640_000
        else "✨ Premium Residence" if price < 807_000 else "👑 Luxury Estate")
pos = float(np.clip((price - P_MIN) / (P_MAX - P_MIN), 0, 1)) * 100

with right:
    st.markdown(f'<div class="result"><div class="tier">{tier}</div>'
                f'<div class="price">${price:,.0f}</div>'
                f'<div class="delta">{"▲" if diff >= 0 else "▼"} ${abs(diff):,.0f} '
                f'({diff / P_AVG * 100:+.1f}%) vs. average home</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="meter"><div class="pin" style="left:{pos:.1f}%">📍</div></div>'
                f'<div class="scale"><span>Cheapest in data<br>${P_MIN / 1000:,.0f}k</span>'
                f'<span style="text-align:right">Priciest in data<br>${P_MAX / 1000:,.1f}k</span></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div style="margin-top:14px"><span class="chip">💰 income {inc:.1f}</span>'
                f'<span class="chip">🕰️ {age} yrs</span><span class="chip">🛋️ {rooms:.1f} rooms</span>'
                f'<span class="chip">👨‍👩‍👧 {occ:.1f} people</span><span class="chip">📍 {place}</span></div>',
                unsafe_allow_html=True)

st.markdown("&nbsp;")
t1, t2, t3 = st.tabs(["📈 What if income changes?", "⚡ What moves the price most?", "🕰️ What if the house ages?"])

with t1:
    xs = np.linspace(*R["MedInc"], 40)
    sweep = pd.concat([row] * 40, ignore_index=True).assign(MedInc=xs)
    st.line_chart(pd.DataFrame({"Predicted price": predict(sweep)}, index=pd.Index(xs.round(2), name="Income (× $10k)")),
                  color="#ff6bb5")
    st.caption("Everything else stays fixed at your current choices.")

with t2:
    swing = {}
    for label, key in [("Income", "MedInc"), ("House age", "HouseAge"), ("Rooms", "AveRooms"),
                       ("Occupants", "AveOccup"), ("Latitude", "Latitude"), ("Longitude", "Longitude")]:
        lo_hi = pd.concat([row, row], ignore_index=True)
        lo_hi[key] = R[key]
        p = predict(lo_hi)
        swing[label] = abs(p[1] - p[0])
    st.bar_chart(pd.Series(swing, name="Price swing across full range").sort_values(ascending=False), color="#7afcff")
    st.caption("How much the price changes when a feature goes from its lowest to its highest value, "
               "keeping the others fixed. Tiny bars mean that feature barely matters to your model.")

with t3:
    ages = np.arange(R["HouseAge"][0], R["HouseAge"][1] + 1)
    sweep = pd.concat([row] * len(ages), ignore_index=True).assign(HouseAge=ages)
    st.area_chart(pd.DataFrame({"Predicted price": predict(sweep)}, index=pd.Index(ages, name="House age (years)")),
                  color="#ffd166")

st.caption("Estimates come from your saved machine-learning model and use the same units as the Price column "
           "in your dataset (shown here with a $ sign). Sliders are limited to the ranges seen in training, "
           "so predictions never extrapolate. This is not a market valuation.")
