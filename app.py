import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_squared_error, r2_score
)

# --------------------------------------------------
st.set_page_config("ML Dashboard", layout="wide")

# ---------------- DIRECTORIES ----------------
BASE_DIR = os.getcwd()
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

# ---------------- PINK + GRAY CSS ----------------
def css():
    st.markdown("""
    <style>
    body { background: #f2f2f2; font-family: 'Segoe UI', sans-serif; }
    .app-title {
        font-size: 42px; font-weight: 900; text-align: center;
        background: linear-gradient(90deg,#ec4899,#db2777);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .section-header {
        font-size: 26px; font-weight: 700;
        border-left: 6px solid #ec4899;
        padding-left: 12px; margin-top: 35px;
        color: #374151;
    }
    .card {
        background: white; padding: 22px;
        border-radius: 16px;
        box-shadow: 0 8px 18px rgba(0,0,0,0.15);
        margin-top: 18px;
    }
    section[data-testid="stSidebar"] {
        background: #e5e7eb;
        border-right: 3px solid #ec4899;
    }
    </style>
    """, unsafe_allow_html=True)

css()

st.markdown('<div class="app-title">ML Supervised Learning Dashboard</div>', unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Settings")

task_type = st.sidebar.selectbox("Select Task", ["Classification", "Regression"])

if task_type == "Classification":
    algorithm = st.sidebar.selectbox(
        "Algorithm",
        ["KNN", "Naive Bayes", "Decision Tree", "SVM", "Logistic Regression", "Random Forest"]
    )
else:
    algorithm = st.sidebar.selectbox(
        "Algorithm",
        ["KNN", "Decision Tree", "SVM",
         "Linear / Multiple Linear Regression",
         "Polynomial Regression", "Random Forest"]
    )

if algorithm == "KNN":
    k = st.sidebar.slider("K Neighbors", 1, 25, 5)
if algorithm == "Decision Tree":
    max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
if algorithm == "Random Forest":
    n_estimators = st.sidebar.slider("No. of Trees", 50, 300, 100)
if algorithm == "SVM":
    kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])
if algorithm == "Polynomial Regression":
    poly_degree = st.sidebar.slider("Polynomial Degree", 2, 6, 2)

# ---------------- LOAD DATA ----------------
st.markdown('<div class="section-header">Step 1: Load Dataset</div>', unsafe_allow_html=True)

source = st.radio("Choose Dataset", ["Use Iris Dataset", "Upload CSV"])
df = sns.load_dataset("iris") if source == "Use Iris Dataset" else None

if source == "Upload CSV":
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)

if df is None:
    st.stop()

st.dataframe(df.head())
st.write("Shape:", df.shape)
st.write("Missing Values:")
st.write(df.isnull().sum())

# ---------- ONE RAW BUTTON ----------
st.markdown('<div class="section-header">Raw Dataset</div>', unsafe_allow_html=True)

raw_csv = df.to_csv(index=False)
raw_name = f"raw_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

if st.download_button("⬇️ Save & Download Raw Dataset", raw_csv, raw_name, "text/csv"):
    df.to_csv(os.path.join(RAW_DIR, raw_name), index=False)

# ---------------- CLEANING ----------------
st.markdown('<div class="section-header">Step 2: Data Cleaning</div>', unsafe_allow_html=True)

strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Drop Rows"])
df_clean = df.copy()

if strategy == "Drop Rows":
    df_clean.dropna(inplace=True)
else:
    for col in df_clean.columns:
        if df_clean[col].dtype != "object":
            df_clean[col].fillna(
                df_clean[col].mean() if strategy == "Mean" else df_clean[col].median(),
                inplace=True
            )

# ---------- ONE CLEANED BUTTON ----------
st.markdown('<div class="section-header">Cleaned Dataset</div>', unsafe_allow_html=True)

clean_csv = df_clean.to_csv(index=False)
clean_name = f"cleaned_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

if st.download_button("⬇️ Save & Download Cleaned Dataset", clean_csv, clean_name, "text/csv"):
    df_clean.to_csv(os.path.join(CLEAN_DIR, clean_name), index=False)

# ---------------- TARGET ----------------
st.markdown('<div class="section-header">Step 3: Target Selection</div>', unsafe_allow_html=True)

target = st.selectbox("Select Target Column", df_clean.columns)

X = df_clean.drop(columns=[target])
y = df_clean[target]

for col in X.columns:
    if X[col].dtype == "object":
        X[col] = LabelEncoder().fit_transform(X[col])

if task_type == "Classification":
    if y.dtype != "object" and y.nunique() > 20:
        st.error("❌ Continuous target selected. Switch to Regression.")
        st.stop()
    y = LabelEncoder().fit_transform(y)
else:
    if y.dtype == "object":
        st.error("❌ Categorical target selected. Switch to Classification.")
        st.stop()

# ---------------- SPLIT ----------------
X_scaled = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# ---------------- MODEL ----------------
st.markdown('<div class="section-header">Step 4: Train Model</div>', unsafe_allow_html=True)

if algorithm == "KNN":
    model = KNeighborsClassifier(k) if task_type == "Classification" else KNeighborsRegressor(k)
elif algorithm == "Naive Bayes":
    model = GaussianNB()
elif algorithm == "Decision Tree":
    model = DecisionTreeClassifier(max_depth=max_depth) if task_type == "Classification" else DecisionTreeRegressor(max_depth=max_depth)
elif algorithm == "SVM":
    model = SVC(kernel=kernel) if task_type == "Classification" else SVR(kernel=kernel)
elif algorithm == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)
elif algorithm == "Linear / Multiple Linear Regression":
    model = LinearRegression()
elif algorithm == "Polynomial Regression":
    poly = PolynomialFeatures(degree=poly_degree)
    X_train = poly.fit_transform(X_train)
    X_test = poly.transform(X_test)
    model = LinearRegression()
elif algorithm == "Random Forest":
    model = RandomForestClassifier(n_estimators=n_estimators) if task_type == "Classification" else RandomForestRegressor(n_estimators=n_estimators)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------- RESULTS ----------------
st.markdown('<div class="section-header">Step 5: Results</div>', unsafe_allow_html=True)

if task_type == "Classification":
    acc = accuracy_score(y_test, y_pred)
    st.markdown(f"<div class='card'><h3>Accuracy: {acc:.3f}</h3></div>", unsafe_allow_html=True)
    fig, ax = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="RdPu")
    st.pyplot(fig)
    st.text(classification_report(y_test, y_pred))
else:
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    st.markdown(
        f"<div class='card'><h3>MSE: {mse:.3f}</h3><h3>R²: {r2:.3f}</h3></div>",
        unsafe_allow_html=True
    )
    fig, ax = plt.subplots()
    plt.scatter(y_test, y_pred, color="#db2777")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    st.pyplot(fig)
