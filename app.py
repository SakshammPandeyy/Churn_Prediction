# app.py
# Streamlit Churn Prediction - Clean UI with automatic feature alignment + model debug view

import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(page_title="Churn Predictor", layout="wide")

# -------------------------
# Helper: load model
# -------------------------
MODEL_PATH = "churn_prediction_model.pkl"

@st.cache_resource
def load_model(path=MODEL_PATH):
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        # return the exception message via None; UI will show a friendly message
        return None, str(e)

# -------------------------
# Helper: preprocess single input
# -------------------------
def preprocess_single(inputs: dict) -> pd.DataFrame:
    """Create a single-row DataFrame from user inputs.
       Adjust mappings here if your model uses different names.
    """
    df = pd.DataFrame([inputs])

    # common mapping used in many churn datasets
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

    # one-hot encode Geography to create Geography_France ... if present
    if "Geography" in df.columns:
        geo = pd.get_dummies(df["Geography"], prefix="Geography")
        df = pd.concat([df.drop(columns=["Geography"]), geo], axis=1)

    return df

# -------------------------
# Helper: align features to model
# -------------------------
def align_features(df: pd.DataFrame, model):
    """
    Align df to model expected input.
    Returns: (aligned_df, info_dict)
    info_dict contains 'expected', 'added', 'dropped', 'keras_input_len'
    """
    info = {"expected": None, "added": [], "dropped": [], "keras_input_len": None}

    # Try scikit-learn style
    try:
        if hasattr(model, "feature_names_in_"):
            expected = list(model.feature_names_in_)
            info["expected"] = expected
    except Exception:
        expected = None

    # If sklearn names not found, try Keras input shape
    if info["expected"] is None:
        try:
            # For Keras Sequential/Functional models
            if hasattr(model, "input_shape") and model.input_shape is not None:
                info["keras_input_len"] = int(model.input_shape[-1])
        except Exception:
            info["keras_input_len"] = None

    # If we have expected column names (list), add missing and drop extras
    if isinstance(info["expected"], list):
        for col in info["expected"]:
            if col not in df.columns:
                df[col] = 0
                info["added"].append(col)
        # drop extras that are not in expected
        for col in list(df.columns):
            if col not in info["expected"]:
                df = df.drop(columns=[col])
                info["dropped"].append(col)
        df = df.reindex(columns=info["expected"], fill_value=0)
        return df, info

    # If we only have keras_input_len, pad or trim columns (best-effort)
    if info["keras_input_len"] is not None:
        expected_len = info["keras_input_len"]
        current_len = df.shape[1]
        if current_len < expected_len:
            # pad with zero columns
            for i in range(current_len, expected_len):
                pad_name = f"_pad_{i}"
                df[pad_name] = 0
                info["added"].append(pad_name)
        elif current_len > expected_len:
            # drop rightmost columns (best-effort; user should inspect)
            to_drop = list(df.columns[expected_len:])
            df = df.iloc[:, :expected_len]
            info["dropped"].extend(to_drop)
        return df, info

    # Nothing known about model features -> return as-is
    return df, info

# -------------------------
# UI Layout
# -------------------------
st.markdown("<h1 style='text-align:center'>Customer Churn Predictor</h1>", unsafe_allow_html=True)
col1, col2 = st.columns([1, 2])

# Sidebar style replacement: use left column for inputs for nicer wide layout
with col1:
    st.header("Customer Details")
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=18, max_value=120, value=35)
    tenure = st.slider("Tenure (years)", 0, 10, 3)
    balance = st.number_input("Balance", min_value=0.0, format="%.2f", value=10000.0)
    num_products = st.selectbox("Number of Products", [1,2,3,4], index=0)
    has_cr_card = st.radio("Has Credit Card?", ["Yes","No"], index=0)
    is_active_member = st.radio("Is Active Member?", ["Yes","No"], index=0)
    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, format="%.2f", value=50000.0)

    # Final action
    predict_btn = st.button("Predict Churn")

with col2:
    # Load model and show status
    model_load = load_model()
    if isinstance(model_load, tuple):
        model, load_err = model_load
    else:
        model = model_load
        load_err = None

    if model is None:
        st.error("Model not loaded." + (f" Error: {load_err}" if load_err else ""))
        model_info_available = False
    else:
        st.success("Model loaded successfully.")
        model_info_available = True

    # Collapsible debug info
    with st.expander("Model information (click to expand)", expanded=False):
        if not model_info_available:
            st.write("No model information available. Fix model load first.")
        else:
            st.write("Model type:", type(model))
            # try to show sklearn feature names
            try:
                if hasattr(model, "feature_names_in_"):
                    st.write("Expected features (model.feature_names_in_):")
                    st.write(list(model.feature_names_in_))
                else:
                    st.write("No feature_names_in_ on model.")
            except Exception:
                st.write("Could not read model.feature_names_in_.")
            # try keras input shape
            try:
                if hasattr(model, "input_shape"):
                    st.write("Keras input_shape:", model.input_shape)
            except Exception:
                pass

    # Results area
    result_box = st.empty()

    if predict_btn:
        # build input dict
        in_has_cr = 1 if has_cr_card == "Yes" else 0
        in_active = 1 if is_active_member == "Yes" else 0

        single_inputs = {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": in_has_cr,
            "IsActiveMember": in_active,
            "EstimatedSalary": estimated_salary,
        }

        if model is None:
            st.error("Can't predict because the model failed to load. Install required packages and restart the app.")
        else:
            try:
                # preprocess and align
                xf = preprocess_single(single_inputs)
                xf_aligned, info = align_features(xf, model)

                # show debug info briefly
                debug_msgs = []
                if info.get("expected") is not None:
                    debug_msgs.append(("Model expected", info["expected"]))
                if info.get("keras_input_len") is not None:
                    debug_msgs.append(("Keras input len", info["keras_input_len"]))
                if info.get("added"):
                    debug_msgs.append(("Added columns", info["added"]))
                if info.get("dropped"):
                    debug_msgs.append(("Dropped columns", info["dropped"]))

                # Perform prediction - handle sklearn-like and keras-like models
                prob = None
                if hasattr(model, "predict_proba") and not hasattr(model, "input_shape"):
                    # sklearn style
                    probs = model.predict_proba(xf_aligned)
                    prob = float(probs[:, 1][0])
                else:
                    # keras style - feed numpy array
                    arr = xf_aligned.to_numpy().astype(np.float32)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    pred = model.predict(arr)
                    pred = np.array(pred)
                    if pred.ndim == 2 and pred.shape[1] > 1:
                        prob = float(pred[0, 1])
                    else:
                        prob = float(pred.ravel()[0])

                cls = int(prob >= 0.5)
                result_box.success(f"Predicted churn: {cls} (1=churn, 0=stay) — probability: {prob:.4f}")

                # show debug details in a small section under result
                if debug_msgs:
                    with st.expander("Prediction details"):
                        for k, v in debug_msgs:
                            st.write(f"**{k}:**")
                            st.write(v)
                        st.write("Input shape sent to model:", xf_aligned.shape)
                        st.write("Final input columns:", list(xf_aligned.columns))
            except Exception as e:
                st.error("Prediction failed: " + str(e))
                # also show shapes to help debug
                try:
                    st.write("Prepared input shape:", xf_aligned.shape)
                    st.write("Prepared input columns:", list(xf_aligned.columns))
                except Exception:
                    pass

# Footer (small)
st.markdown("---")
st.markdown("<small>Simple Churn predictor · UI only — Model must be present as <code>churn_prediction_model.pkl</code></small>", unsafe_allow_html=True)
