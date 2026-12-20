"""Local Streamlit interface for the fitted penguin pipeline."""
from base64 import b64encode
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/penguin_classifier.pkl"
DATA = ROOT / "dataset/penguins.csv"
st.set_page_config(page_title="Penguin Field Guide", page_icon="🐧", layout="wide")


@st.cache_resource
def load_project(model_timestamp, data_timestamp):
    # Reproduce notebook 03's split to derive the same validation limits.
    data = pd.read_csv(DATA).drop_duplicates().dropna(subset=["species"])
    train, _ = train_test_split(data, test_size=0.2, random_state=42, stratify=data.species)
    return joblib.load(MODEL), train


def landscape(species):
    """Draw a small field illustration with the species' facial markings."""
    markings = {
        "Gentoo": '<path fill="white" d="M275 58 Q280 34 302 42 L291 56 Z"/>',
        "Chinstrap": '<path fill="white" d="M282 63 Q297 44 318 57 L314 95 L285 86Z"/>'
                     '<path d="M277 65 Q290 86 314 80" fill="none" stroke="#102c40" stroke-width="3"/>',
        "Adelie": '<circle cx="303" cy="60" r="6" fill="white"/>',
    }
    beak = "#ff9548" if species == "Gentoo" else "#273c4c"
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 238">
      <defs><linearGradient id="sky" x2="0" y2="1">
        <stop stop-color="#91d4de"/><stop offset="1" stop-color="#e4f6ee"/>
      </linearGradient></defs>
      <path fill="url(#sky)" d="M0 0H520V238H0Z"/>
      <circle fill="#ffda91" cx="396" cy="65" r="39"/>
      <path fill="#f5ffff" d="M0 93L62 49 90 73 112 57 210 128 383 118 469 60 520 93V166H0Z"/>
      <path fill="#8ab9cf" d="M0 93L62 49 45 87 73 79 111 130H0ZM112 57L98 89 123 82 151 123 203 128ZM469 60L441 106 461 96 489 131 520 119 520 93Z"/>
      <path fill="#5f98b5" d="M0 104L68 124 156 96 225 129 367 120 422 99 493 122 520 108V159H0Z"/>
      <path fill="#38869c" d="M0 132H520V238H0Z"/>
      <path stroke="#8dd7df" stroke-width="3" d="M0 149H105M123 144H181M371 145H472M409 155H520M28 169H152"/>
      <path fill="#b8e1ec" d="M0 178L99 159 181 176 350 164 520 183V238H0Z"/>
      <path fill="#f4fcff" d="M0 199L169 169 316 181 451 164 520 171V238H0Z"/>
      <ellipse cx="261" cy="207" rx="85" ry="8" fill="#c5e4ee"/>
      <path fill="#f89845" d="M244 194L272 206Q256 213 231 205L235 195M277 196L310 204Q304 210 272 207Z"/>
      <path fill="#102c40" d="M225 194Q202 154 245 85Q256 69 261 54C273 22 316 35 318 59Q321 69 308 80Q289 89 300 117Q327 185 287 201Q251 209 225 194Z"/>
      <path fill="#fffefa" d="M308 76Q287 90 300 117Q327 185 287 201Q253 206 245 180Q234 141 283 85Z"/>
      <path fill="#21445d" d="M256 94Q224 96 190 167Q196 177 239 140Q264 114 256 94Z"/>
      {markings[species]}
      <path fill="{beak}" d="M315 57L350 67 314 70Z"/>
      <circle cx="303" cy="60" r="3.7" fill="#0c2030"/><circle cx="304" cy="59" r="1.3" fill="white"/>
      <path fill="none" stroke="#42778b" stroke-width="2" d="M153 41q7 -2 12 5q5 -8 13 -7M189 27q5 -2 9 3q4 -6 9 -5"/>
    </svg>"""
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


st.html("""
<style>
[data-testid="stAppViewContainer"] {background:#f1f6f7;color:#143247}
[data-testid="stHeader"] {background:transparent}
.stMainBlockContainer {max-width:1120px;padding:3rem 2rem}
.st-key-inputs,.st-key-result {background:white;border:1px solid #dce7e9;
  border-radius:22px;padding:24px;box-shadow:0 8px 24px #183c5008}
.eyebrow {font:700 11px sans-serif;color:#13756f;letter-spacing:2px;text-transform:uppercase}
.title,.species {font: bold clamp(34px,4vw,52px)/1.1 Georgia,serif;letter-spacing:-1.5px;color:#103248}
.title {margin:8px 0 22px}
.species {font-size:38px;margin:5px 0}
.section {font: bold 24px Georgia,serif;color:#143247}
.scene {width:100%;display:block;border-radius:14px}
.row {display:flex;justify-content:space-between;align-items:center;gap:10px}
.track {background:#e7eff1;height:8px;border-radius:8px;margin:6px 0 13px;overflow:hidden}
.fill {background:#12847d;height:100%;border-radius:8px}
.votes {font-size:14px;color:#365568}
.share {color:#13756f;font:bold 30px Georgia,serif}
@media(max-width:650px){.stMainBlockContainer{padding:3rem 1rem}.st-key-inputs,.st-key-result{padding:16px}}
</style>
<div class="eyebrow">Palmer Archipelago &nbsp; / &nbsp; Field guide</div>
<div class="title">Penguin species predictor</div>
""")

if not MODEL.exists() or not DATA.exists():
    st.error("Restore dataset/penguins.csv and run notebooks 03–05 to generate the model.")
    st.stop()

model, train = load_project(MODEL.stat().st_mtime_ns, DATA.stat().st_mtime_ns)
measurements = {
    "culmen_length_mm": "Bill length (mm)",
    "culmen_depth_mm": "Bill depth (mm)",
    "flipper_length_mm": "Flipper length (mm)",
    "body_mass_g": "Body mass (g)",
}
examples = train.dropna().groupby("species").first()


def use_example(name):
    for feature in model.feature_names_in_:
        st.session_state[feature] = examples.loc[name, feature]


if "island" not in st.session_state:
    use_example("Gentoo")

left, right = st.columns([1.08, 1], gap="medium")
with left, st.container(key="inputs"):
    st.html('<div class="section">Field measurements</div>')
    st.caption("Load a sample from the training data or enter your own values.")
    for col, name in zip(st.columns(3), examples.index):
        col.button(name, on_click=use_example, args=(name,), width="stretch")
    values = {}
    for col, feature in zip(st.columns(2), ["island", "sex"]):
        choices = sorted(train[feature].dropna().unique())
        values[feature] = col.selectbox(feature.title(), choices, key=feature)
    for feature, label in measurements.items():
        low, high = train[feature].agg(["min", "max"])
        margin = (high - low) * 0.1
        values[feature] = st.slider(
            label, min_value=round(float(low - margin), 2),
            max_value=round(float(high + margin), 2), key=feature,
            step=1.0 if feature == "body_mass_g" else 0.1,
            format="%.0f" if feature == "body_mass_g" else "%.1f",
        )
    st.caption("The prediction updates automatically as you adjust the measurements.")

record = pd.DataFrame([values], columns=model.feature_names_in_)
species = model.predict(record)[0]
scores = pd.Series(model.predict_proba(record)[0], index=model.classes_)
neighbors = model.named_steps["classifier"].n_neighbors
with right, st.container(key="result"):
    st.html(f"""
    <img class="scene" src="{landscape(species)}" alt="{species} penguin on Antarctic ice">
    <div class="row" style="margin-top:22px">
      <div><div class="eyebrow">Predicted species</div><div class="species">{species}</div></div>
      <div class="share">{scores[species]:.0%}</div>
    </div>""")
    st.caption(f"{round(scores[species] * neighbors)} of the {neighbors} nearest training penguins are {species}.")
    bars = ""
    for name, score in scores.sort_values(ascending=False).items():
        bars += f"""
        <div class="row votes"><b>{name}</b><span>{score:.0%}</span></div>
        <div class="track"><div class="fill" style="width:{score:.0%}"></div></div>"""
    st.html(bars)
    with st.expander("How to read this prediction"):
        st.write("The saved KNN model compares the scaled measurements and encoded island and sex with training records. Each bar shows the share of nearest neighbors voting for that species. Even a unanimous vote can be wrong.")
        st.write("Slider limits extend each training range by 10% at both ends. These are dataset-specific limits.")

