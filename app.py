import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Pakistan Air Quality Intelligence",
    page_icon="🌍",
    layout="wide"
)

DEVICE = torch.device("cpu")

st.markdown("""
<style>
.stApp {background-color: #0e1117;}
[data-testid="stMetric"] {
    background: #18212f;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #263449;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ARCHITECTURES ----------------

class ANN_Model(nn.Module):
    def __init__(self, input_size=744, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class LSTM_Model(nn.Module):
    def __init__(self, input_size=31, hidden_size=128, num_classes=6):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=128, max_len=100):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].transpose(0, 1)


class Transformer_Model(nn.Module):
    def __init__(
        self, input_size=31, d_model=128,
        num_heads=4, num_layers=2, num_classes=6
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.2,
            batch_first=True,
            activation="gelu"
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        return self.classifier(x[:, -1, :])


# ---------------- DATA LOADING ----------------

@st.cache_data
def load_data():
    data = pd.read_csv(DATA / "pakistan_air_quality_final_clean_v2.csv")
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    return data


@st.cache_data
def load_metadata():
    with open(DATA / "prepared" / "metadata.json") as f:
        return json.load(f)


@st.cache_data
def load_comparison():
    return pd.read_csv(RESULTS / "final_model_comparison.csv")


df = load_data()
metadata = load_metadata()
comparison = load_comparison()

FEATURE_NAMES = metadata["feature_names"]
LABEL_MAPPING = metadata["label_mapping"]
ID_TO_LABEL = {v: k for k, v in LABEL_MAPPING.items()}

CITIES = sorted(df["city"].unique())

MODEL_OPTIONS = [
    "Logistic Regression",
    "Linear SVM",
    "Random Forest",
    "Extra Trees",
    "ANN",
    "LSTM",
    "Transformer"
]


# ---------------- PREPROCESSING ----------------

@st.cache_resource
def load_scaler():
    return joblib.load(MODELS / "scaler.pkl")


@st.cache_data
def prepare_features():
    data = df.copy()

    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

    data["wind_direction_sin"] = np.sin(
        2 * np.pi * data["wind_direction"] / 360
    )
    data["wind_direction_cos"] = np.cos(
        2 * np.pi * data["wind_direction"] / 360
    )

    numeric_features = [
        name for name in FEATURE_NAMES
        if not name.startswith("city_")
    ]

    city_dummies = pd.get_dummies(
        data["city"], prefix="city", dtype=int
    )

    X = pd.concat(
        [data[numeric_features], city_dummies],
        axis=1
    )

    X = X.reindex(columns=FEATURE_NAMES, fill_value=0)

    unscaled = [
        "is_weekend",
        "hour_sin", "hour_cos",
        "month_sin", "month_cos",
        "wind_direction_sin", "wind_direction_cos"
    ]

    scale_columns = [
        col for col in numeric_features
        if col not in unscaled
    ]

    scaler = load_scaler()

    if len(scale_columns) != scaler.n_features_in_:
        raise ValueError(
            f"Scaler expects {scaler.n_features_in_} features, "
            f"but preprocessing generated {len(scale_columns)}."
        )

    X.loc[:, scale_columns] = scaler.transform(
        X[scale_columns]
    )

    return X.astype(np.float32)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model(model_name):
    ml_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Linear SVM": "linear_svm.pkl",
        "Random Forest": "random_forest.pkl",
        "Extra Trees": "extra_trees.pkl"
    }

    if model_name in ml_files:
        return joblib.load(MODELS / ml_files[model_name])

    if model_name == "ANN":
        model = ANN_Model()
        path = MODELS / "ann_model.pth"

    elif model_name == "LSTM":
        model = LSTM_Model()
        path = MODELS / "lstm_model.pth"

    elif model_name == "Transformer":
        model = Transformer_Model()
        path = MODELS / "transformer_model.pth"

    else:
        raise ValueError("Unknown model selected.")

    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    return model


# ---------------- PREDICTION ENGINE ----------------

def predict_aqi(model_name, sequence):
    model = load_model(model_name)

    if model_name in [
        "Logistic Regression", "Linear SVM",
        "Random Forest", "Extra Trees"
    ]:
        model_input = sequence.reshape(1, 744)
        prediction = int(model.predict(model_input)[0])

        scores = None
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(model_input)[0]

        return prediction, scores

    tensor = torch.tensor(
        sequence[np.newaxis, :, :],
        dtype=torch.float32
    ).to(DEVICE)

    if model_name == "ANN":
        tensor = tensor.reshape(1, 744)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()

    return int(np.argmax(probabilities)), probabilities


# ---------------- SIDEBAR ----------------

st.sidebar.title("🌍 Air Quality AI")
st.sidebar.caption("Pakistan Multi-City Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "AQI Prediction",
        "Model Comparison",
        "Prediction History",
        "About Project"
    ]
)



# ---------------- HOME ----------------

if page == "Home":

    st.markdown("""
    <div style="padding: 10px 0 20px 0;">
        <h1 style="margin-bottom:5px;">
            🌍 Pakistan Air Quality Intelligence
        </h1>
        <p style="color:#94A3B8;font-size:16px;">
            Multi-City Air Quality Prediction & Analytics Platform
        </p>
    </div>
    """, unsafe_allow_html=True)

    # KPI CARDS
    total_cities = df["city"].nunique()
    total_records = len(df)
    total_models = len(MODEL_OPTIONS)
    total_categories = df["aqi_category"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🏙️ Cities Covered", total_cities)
    c2.metric("📊 Hourly Observations", f"{total_records:,}")
    c3.metric("🤖 AI Models", total_models)
    c4.metric("🌡️ AQI Categories", total_categories)

    st.caption(
        f"Dataset period: {df['timestamp'].min():%d %b %Y} "
        f"— {df['timestamp'].max():%d %b %Y}"
    )

    st.divider()

    # CITY COVERAGE
    st.subheader("📍 Geographic Coverage")

    city_counts = (
        df.groupby("city")
        .size()
        .reset_index(name="Records")
        .sort_values("Records", ascending=True)
    )

    fig = px.bar(
        city_counts,
        x="Records",
        y="city",
        orientation="h",
        color="Records",
        text="Records",
        color_continuous_scale="Teal",
        template="plotly_dark",
        title="Hourly Data Distribution Across Cities"
    )

    fig.update_layout(
        height=430,
        coloraxis_showscale=False,
        yaxis_title="",
        xaxis_title="Number of Observations",
        margin=dict(l=10, r=20, t=55, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # AQI DISTRIBUTION
    left, right = st.columns([1, 1])

    with left:
        st.subheader("🌡️ AQI Category Distribution")

        counts = (
            df["aqi_category"]
            .value_counts()
            .reset_index()
        )
        counts.columns = ["Category", "Records"]

        fig = px.pie(
            counts,
            names="Category",
            values="Records",
            hole=0.55,
            template="plotly_dark",
            title="Distribution of Recorded Categories"
        )

        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("🏆 Model Performance Leaderboard")

        leaderboard = comparison.sort_values(
            "Accuracy", ascending=False
        ).copy()

        fig = px.bar(
            leaderboard,
            x="Accuracy",
            y="Model",
            orientation="h",
            color="Accuracy",
            text_auto=".1%",
            color_continuous_scale="Teal",
            template="plotly_dark",
            title="Test-Set Accuracy"
        )

        fig.update_layout(
            height=400,
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title="Accuracy",
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # BEST MODEL INSIGHTS
    st.subheader("🧠 Model Evaluation Highlights")

    best_accuracy = comparison.loc[
        comparison["Accuracy"].idxmax()
    ]

    best_f1 = comparison.loc[
        comparison["Macro F1"].idxmax()
    ]

    best_recall = comparison.loc[
        comparison["Macro Recall"].idxmax()
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Highest Accuracy",
        best_accuracy["Model"],
        f"{best_accuracy['Accuracy']:.2%}"
    )

    b.metric(
        "Highest Macro F1",
        best_f1["Model"],
        f"{best_f1['Macro F1']:.2%}"
    )

    c.metric(
        "Highest Macro Recall",
        best_recall["Model"],
        f"{best_recall['Macro Recall']:.2%}"
    )

    st.info(
        "Research note: This platform performs inference using "
        "historical observations. It does not currently connect "
        "to live air-quality sensors or provide live forecasts. "
        "AQI categories are derived from PM2.5 thresholds."
    )


# ---------------- AQI PREDICTION ----------------

elif page == "AQI Prediction":

    st.title("🔍 Air Quality Prediction")
    st.caption("AI-powered historical air-quality classification across Pakistan.")

    st.info(
        "The system uses the preceding 24 hourly observations "
        "to classify air quality at the selected historical timestamp. "
        "This is not a live sensor forecast."
    )

    st.subheader("Prediction Configuration")

    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox("📍 Select City", CITIES)

    city_data = (
        df[df["city"] == city]
        .sort_values("timestamp")
        .reset_index()
    )

    timestamp_options = (
        city_data["timestamp"].iloc[24:]
        .dt.strftime("%Y-%m-%d %H:%M")
        .tolist()
    )

    with col2:
        selected_time = st.selectbox(
            "🕒 Target Timestamp",
            timestamp_options,
            index=len(timestamp_options) - 1
        )

    model_name = st.selectbox(
        "🤖 Select AI Model",
        MODEL_OPTIONS
    )

    descriptions = {
        "Logistic Regression": "Classical linear classification",
        "Linear SVM": "Linear Support Vector Machine",
        "Random Forest": "Decision-tree ensemble",
        "Extra Trees": "Extremely randomized tree ensemble",
        "ANN": "Artificial Neural Network",
        "LSTM": "Long Short-Term Memory network",
        "Transformer": "Transformer Encoder network"
    }

    st.caption("Selected model: " + descriptions[model_name])

    a, b, c = st.columns(3)
    a.metric("Input Window", "24 Hours")
    b.metric("Input Features", "31")
    c.metric("AQI Categories", "6")

    if st.button(
        "🚀 Generate AQI Prediction",
        type="primary",
        use_container_width=True
    ):
        try:
            with st.spinner("Running prediction..."):

                feature_matrix = prepare_features()
                target_time = pd.Timestamp(selected_time)

                positions = city_data.index[
                    city_data["timestamp"] == target_time
                ].tolist()

                if not positions:
                    raise ValueError("Selected timestamp not found.")

                position = positions[0]

                if position < 24:
                    raise ValueError("Not enough historical observations.")

                original_indices = city_data["index"].iloc[
                    position - 24:position
                ].tolist()

                sequence = feature_matrix.loc[
                    original_indices
                ].to_numpy(dtype=np.float32)

                if sequence.shape != (24, 31):
                    raise ValueError(
                        f"Unexpected input shape: {sequence.shape}"
                    )

                prediction, scores = predict_aqi(
                    model_name, sequence
                )

                predicted_label = ID_TO_LABEL[prediction]
                actual_label = city_data.iloc[position]["aqi_category"]

            st.session_state["last_prediction"] = {
                "city": city,
                "timestamp": selected_time,
                "model": model_name,
                "prediction": predicted_label,
                "actual": actual_label
            }

            if "prediction_history" not in st.session_state:
                st.session_state["prediction_history"] = []

            st.session_state["prediction_history"].append({
                "City": city,
                "Timestamp": selected_time,
                "Model": model_name,
                "Predicted AQI": predicted_label,
                "Recorded AQI": actual_label,
                "Match": "Yes" if predicted_label == actual_label else "No"
            })

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]

        st.divider()
        st.subheader("📋 Prediction Results")

        is_match = result["prediction"] == result["actual"]

        st.markdown(
            f"""
            <div style="
                background:linear-gradient(110deg,#10283b,#172b3e);
                border:1px solid #24516b;
                border-radius:14px;
                padding:22px;
                margin:12px 0;">
                <div style="color:#94a3b8;font-size:13px;">
                    PREDICTED AQI CATEGORY
                </div>
                <div style="
                    color:#55c8ff;font-size:27px;
                    font-weight:700;margin-top:8px;">
                    {result["prediction"]}
                </div>
                <div style="color:#94a3b8;margin-top:12px;">
                    {result["city"]} | {result["timestamp"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        a, b, c = st.columns(3)

        a.metric("Predicted Category", result["prediction"])
        b.metric("Recorded Category", result["actual"])
        c.metric(
            "Historical Match",
            "Correct" if is_match else "Different"
        )

        if is_match:
            st.success("Prediction matches the recorded dataset category.")
        else:
            st.warning("Prediction differs from the recorded dataset category.")

        st.caption("Model: " + result["model"])

        st.warning(
            "The recorded category is derived from PM2.5 thresholds, "
            "not independently verified official AQI ground truth."
        )


# ---------------- MODEL COMPARISON ----------------

elif page == "Model Comparison":

    st.title("📊 AI Model Performance Analytics")
    st.caption(
        "Comparative evaluation of Machine Learning and Deep Learning models."
    )

    required = [
        "Accuracy", "Macro Precision",
        "Macro Recall", "Macro F1", "Weighted F1"
    ]

    missing = [col for col in required if col not in comparison.columns]

    if missing:
        st.error(f"Missing evaluation columns: {missing}")
    else:
        best_accuracy = comparison.loc[comparison["Accuracy"].idxmax()]
        best_f1 = comparison.loc[comparison["Macro F1"].idxmax()]
        best_recall = comparison.loc[comparison["Macro Recall"].idxmax()]

        st.subheader("🏆 Performance Highlights")

        a, b, c = st.columns(3)

        a.metric(
            "Highest Accuracy",
            best_accuracy["Model"],
            f'{best_accuracy["Accuracy"]:.2%}'
        )

        b.metric(
            "Highest Macro F1",
            best_f1["Model"],
            f'{best_f1["Macro F1"]:.2%}'
        )

        c.metric(
            "Highest Macro Recall",
            best_recall["Model"],
            f'{best_recall["Macro Recall"]:.2%}'
        )

        st.divider()

        st.subheader("📈 Metric Explorer")

        metric = st.selectbox(
            "Choose Evaluation Metric",
            required,
            index=0
        )

        chart_df = comparison.sort_values(metric, ascending=True)

        fig = px.bar(
            chart_df,
            x=metric,
            y="Model",
            orientation="h",
            color=metric,
            text=chart_df[metric].map(lambda x: f"{x:.2%}"),
            color_continuous_scale="Teal",
            template="plotly_dark",
            title=f"Model Comparison — {metric}"
        )

        fig.update_layout(
            height=470,
            coloraxis_showscale=False,
            xaxis_title=metric,
            yaxis_title="",
            xaxis_tickformat=".0%"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("🧠 Complete Model Performance")

        display_df = comparison.copy()

        st.dataframe(
            display_df.style.format({
                col: "{:.2%}" for col in required
            }),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("⚖️ Machine Learning vs Deep Learning")

        ml_models = [
            "Logistic Regression", "Linear SVM",
            "Random Forest", "Extra Trees"
        ]

        dl_models = ["ANN", "LSTM", "Transformer"]

        ml_data = comparison[
            comparison["Model"].isin(ml_models)
        ]

        dl_data = comparison[
            comparison["Model"].isin(dl_models)
        ]

        left, right = st.columns(2)

        with left:
            st.markdown("### Traditional ML")
            if not ml_data.empty:
                st.metric(
                    "Average Accuracy",
                    f'{ml_data["Accuracy"].mean():.2%}'
                )
                st.metric(
                    "Average Macro F1",
                    f'{ml_data["Macro F1"].mean():.2%}'
                )

        with right:
            st.markdown("### Deep Learning")
            if not dl_data.empty:
                st.metric(
                    "Average Accuracy",
                    f'{dl_data["Accuracy"].mean():.2%}'
                )
                st.metric(
                    "Average Macro F1",
                    f'{dl_data["Macro F1"].mean():.2%}'
                )

        st.info(
            "These metrics represent the original test-set evaluation. "
            "They are not calculated from the individual predictions "
            "made on the AQI Prediction page."
        )


# ---------------- PREDICTION HISTORY ----------------

elif page == "Prediction History":

    st.title("🕒 Prediction History & Analytics")
    st.caption(
        "Review historical inference results generated during this session."
    )

    history = st.session_state.get("prediction_history", [])

    if history:
        history_df = pd.DataFrame(history)

        total = len(history_df)
        correct = (history_df["Match"] == "Yes").sum()
        different = total - correct
        match_rate = correct / total if total else 0

        st.subheader("📊 Session Summary")

        a, b, c, d = st.columns(4)

        a.metric("Total Predictions", total)
        b.metric("Matching Results", int(correct))
        c.metric("Different Results", int(different))
        d.metric("Sample Match Rate", f"{match_rate:.1%}")

        st.divider()

        st.subheader("📋 Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv,
            file_name="air_quality_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        st.subheader("📈 Prediction Match Overview")

        chart_df = pd.DataFrame({
            "Result": ["Matches", "Different"],
            "Count": [int(correct), int(different)]
        })

        fig = px.pie(
            chart_df,
            names="Result",
            values="Count",
            hole=0.55,
            color="Result",
            color_discrete_map={
                "Matches": "#16A34A",
                "Different": "#DC2626"
            },
            template="plotly_dark",
            title="Session Prediction Results"
        )

        st.plotly_chart(fig, use_container_width=True)

        if st.button("🗑️ Clear Prediction History"):
            st.session_state["prediction_history"] = []
            st.rerun()

    else:
        st.info(
            "No predictions have been recorded in this session yet. "
            "Visit AQI Prediction to generate your first result."
        )

    st.divider()

    st.subheader("🌫️ Historical PM2.5 Analysis")
    st.caption(
        "Explore recorded PM2.5 concentration trends in the dataset."
    )

    city_filter = st.selectbox(
        "Select City for Analysis",
        ["All Cities"] + CITIES
    )

    filtered = (
        df if city_filter == "All Cities"
        else df[df["city"] == city_filter]
    )

    fig = px.line(
        filtered,
        x="timestamp",
        y="pm2_5",
        color="city" if city_filter == "All Cities" else None,
        template="plotly_dark",
        title="Historical PM2.5 Concentration",
        labels={
            "timestamp": "Date & Time",
            "pm2_5": "PM2.5 Concentration (µg/m³)",
            "city": "City"
        }
    )

    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)


# ---------------- ABOUT ----------------


elif page == "About Project":

    st.title("ℹ️ About the Project")
    st.caption("Project overview, methodology, technologies and limitations")

    st.markdown("""
    # Pakistan Multi-City Air Quality Prediction System

    An AI-powered academic project that evaluates Machine Learning
    and Deep Learning models for classifying air-quality categories
    across ten major cities of Pakistan.

    The system uses historical air-quality observations and a
    24-hour input window to classify the air-quality category
    associated with the target timestamp.
    """)

    st.divider()

    st.subheader("🎯 Project Objectives")

    st.markdown("""
    - Analyze historical air-quality patterns across Pakistani cities.
    - Compare traditional Machine Learning and Deep Learning models.
    - Evaluate ANN, LSTM and Transformer architectures.
    - Identify model performance using multiple evaluation metrics.
    - Provide an interactive dashboard for historical AQI classification.
    """)

    st.subheader("📊 Dataset Overview")

    a, b, c, d = st.columns(4)
    a.metric("Cities", "10")
    b.metric("Observations", "21,840")
    c.metric("Input Features", "31")
    d.metric("Sequence Length", "24 Hours")

    st.markdown("**Dataset period:** November 2025 – February 2026")

    st.divider()

    st.subheader("🤖 Evaluated Models")

    traditional, deep = st.columns(2)

    with traditional:
        st.markdown("### Traditional Machine Learning")
        st.markdown("""
        - Logistic Regression
        - Linear Support Vector Machine
        - Random Forest
        - Extra Trees
        """)

    with deep:
        st.markdown("### Deep Learning")
        st.markdown("""
        - Artificial Neural Network (ANN)
        - Long Short-Term Memory (LSTM)
        - Transformer Encoder
        """)

    st.divider()

    st.subheader("🛠️ Technology Stack")

    st.markdown("""
    | Technology | Purpose |
    |---|---|
    | Python | Core programming |
    | Pandas & NumPy | Data processing |
    | Scikit-learn | Machine Learning |
    | PyTorch | Deep Learning |
    | Plotly | Interactive visualizations |
    | Streamlit | Dashboard development |
    """)

    st.divider()

    st.subheader("⚠️ Important Limitations")

    st.warning("""
    - This application does not connect to live air-quality sensors.
    - Predictions use the preceding 24 hours of recorded historical data.
    - AQI categories are derived from PM2.5 thresholds and are not
      independently verified official AQI measurements.
    - Model comparison metrics come from the project's held-out test set.
    - Prediction history is stored only during the current application session.
    """)

    st.divider()

    st.markdown("""
    <div style="text-align:center; padding:15px;">
        <h4>Pakistan Multi-City Air Quality Prediction System</h4>
        <p>Developed as an Artificial Intelligence academic project</p>
        <p>Machine Learning • Deep Learning • Time-Series Classification</p>
    </div>
    """, unsafe_allow_html=True)
