
import streamlit as st
import joblib, json, os
import pandas as pd, numpy as np

# ---- Update path if needed ----
HYBRID_MODEL_PATH = "/Users/nishantkumarchauhan/python/manasmitra/model_hybrid.joblib"
EXPECTED_JSON = "expected_features.json"
# -------------------------------

# Load model
if not os.path.exists(HYBRID_MODEL_PATH):
    st.error(f"Hybrid model not found at {HYBRID_MODEL_PATH}. Update path in app.")
    st.stop()
hybrid = joblib.load(HYBRID_MODEL_PATH)

# Load expected feature names
if not os.path.exists(EXPECTED_JSON):
    st.error(f"expected_features.json not found. Save it in current folder.")
    st.stop()
with open(EXPECTED_JSON, "r", encoding="utf-8") as f:
    expected_features = json.load(f)

# likert map (same as used during training)
LIKERT = {
    "Not at all": 0,
    "Several days": 1,
    "More than half the days": 2,
    "Nearly every day": 3
}

st.set_page_config(page_title="Mental Health Ensemble", layout="centered")
st.title("Mental Health Prediction — Questionnaire + HRV (Ensemble)")

st.sidebar.header("Input mode")
mode = st.sidebar.radio("Choose input method", ["Manual (form)", "Upload HRV CSV + Manual Qs"])

# Questionnaire UI fields (PHQ-9 style)
questions = [
 "Little interest or pleasure in doing things",
 "Feeling down, depressed, or hopeless",
 "Trouble falling or staying asleep, or sleeping too much",
 "Feeling tired or having little energy",
 "Poor appetite or overeating",
 "Feeling bad about yourself—or that you are a failure or have let yourself or your family down",
 "Trouble concentrating on things, such as reading the newspaper or watching television",
 "Moving or speaking so slowly that other people could have noticed? Or the opposite—being so fidgety or restless that you have been moving around a lot more than usual",
 "Thoughts that you would be better off dead or of hurting yourself in some way"
]

st.header("Questionnaire (PHQ-9 style)")
q_answers = {}
for q in questions:
    q_answers[q] = st.selectbox(q, options=list(LIKERT.keys()), index=0)

# HRV inputs: allow manual entry or CSV upload
st.header("HRV inputs")
hrv_cols = [c for c in expected_features if any(k in c.lower() for k in ["rr", "sdnn", "rmssd", "pnn", "mean_hr", "num_intervals", "kurt", "skew", "hr"])]
# Show manual inputs
st.subheader("Manual HRV values (fill if you don't upload CSV)")
hrv_vals = {}
col_pairs = []
for c in hrv_cols:
    # default 0 or small reasonable defaults
    default = 0.0
    hrv_vals[c] = st.number_input(label=c, value=float(default), format="%.3f")

st.subheader("Or upload HRV CSV (single-row or multi-row):")
uploaded = st.file_uploader("Upload CSV with HRV columns (optional). If provided, first row will be used.", type=["csv"])
if uploaded is not None:
    try:
        df_hrv = pd.read_csv(uploaded)
        st.write("Preview HRV CSV:")
        st.dataframe(df_hrv.head())
        # select first matching row
        row = df_hrv.iloc[0].to_dict()
        # override manual hrv_vals for keys present
        for k in list(hrv_vals.keys()):
            # match by exact or substring
            if k in row:
                try:
                    hrv_vals[k] = float(row[k])
                except:
                    pass
            else:
                # substring match
                matches = [rk for rk in row.keys() if k.lower() in rk.lower() or rk.lower() in k.lower()]
                if matches:
                    try:
                        hrv_vals[k] = float(row[matches[0]])
                    except:
                        pass
    except Exception as e:
        st.warning("Could not read uploaded CSV: " + str(e))

# Helper to prepare input df (same logic as in notebook)
def prepare_input_row(q_answers, hrv_vals, expected_features, likert_map=LIKERT, fill_value=0.0):
    df = pd.DataFrame(columns=expected_features, index=[0])
    df.loc[0, :] = np.nan
    # fill q
    for k, v in q_answers.items():
        if k in df.columns:
            df.at[0, k] = likert_map.get(v, v) if isinstance(v, str) else v
        else:
            matches = [c for c in df.columns if k.lower() in c.lower()]
            for m in matches:
                df.at[0, m] = likert_map.get(v, v) if isinstance(v, str) else v
    # fill hrv
    for k, v in hrv_vals.items():
        if k in df.columns:
            df.at[0, k] = v
        else:
            matches = [c for c in df.columns if k.lower() in c.lower()]
            for m in matches:
                df.at[0, m] = v
    # one-hot heuristic
    for col in df.columns:
        if pd.isna(df.at[0, col]):
            for rk, rv in q_answers.items():
                if isinstance(rv, str) and rk.lower() in col.lower() and rv.lower() in col.lower():
                    df.at[0, col] = 1
    df = df.fillna(fill_value)
    return df

# Build input and predict
if st.button("Predict"):
    input_df = prepare_input_row(q_answers, hrv_vals, expected_features)
    st.write("Prepared model input (first 20 cols):")
    st.dataframe(input_df.iloc[:, :20])
    try:
        prob = float(hybrid.predict_proba(input_df)[:,1][0])
        label = int(hybrid.predict(input_df)[0])
        st.subheader("Result")
        st.metric("Predicted probability (positive class)", f"{prob:.4f}")
        st.write("Predicted label:", label)
        if prob >= 0.7:
            st.error("Interpretation: High risk — recommend professional follow-up.")
        elif prob >= 0.4:
            st.warning("Interpretation: Moderate risk — monitor and consider follow-up.")
        else:
            st.success("Interpretation: Low risk.")
        # offer download
        out = input_df.copy()
        out["meta_prob"] = prob
        out["label"] = label
        csv = out.to_csv(index=False).encode('utf-8')
        st.download_button("Download result CSV", data=csv, file_name="prediction_result.csv", mime="text/csv")
    except Exception as e:
        st.error("Prediction failed: " + str(e))
