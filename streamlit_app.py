import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

st.title("📊 Face Data Classifier using Random Forest")

# --- Upload training data ---
uploaded_file = st.file_uploader("📂 Upload your training CSV file (with Label column)", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    st.info("Using sample FaceData.csv")
    data = pd.read_csv("FaceData.csv")

# Check for label column
if 'Label' not in data.columns:
    st.error("❌ 'Label' column is missing.")
    st.stop()

st.write("### 🔍 Preview of Training Data", data.head())

# Split features and target
X = data.drop("Label", axis=1)
y = data["Label"]

# --- Handle stratify condition ---
class_counts = Counter(y)
min_class_samples = min(class_counts.values())
if len(data) < 20 or min_class_samples < 2:
    st.warning("⚠️ Dataset too small for stratified split. Proceeding without stratification.")
    stratify_param = None
else:
    stratify_param = y

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=stratify_param, random_state=42
)

# --- Safe SMOTE setup ---
k_neighbors = min(5, min(Counter(y_train).values()) - 1)
k_neighbors = max(k_neighbors, 1)
smote = SMOTE(k_neighbors=k_neighbors, random_state=42)

try:
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
except ValueError as e:
    st.warning(f"⚠️ SMOTE failed: {e}. Using original training data.")
    X_train_resampled, y_train_resampled = X_train, y_train

# --- Scaling ---
scaler = StandardScaler()
X_train_resampled = scaler.fit_transform(X_train_resampled)
X_test = scaler.transform(X_test)

# --- Train Random Forest ---
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42
)
st.write("### ⚙️ Training Random Forest...")
rf.fit(X_train_resampled, y_train_resampled)

# --- Evaluate on validation set ---
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
conf_matrix = confusion_matrix(y_test, y_pred)

st.success(f"✅ Validation Accuracy: {acc * 100:.2f}%")
st.write("### 📄 Classification Report")
st.dataframe(pd.DataFrame(report).transpose())

st.write("### 🔢 Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
st.pyplot(fig)

# --- Feature Importance ---
st.write("### 🌟 Feature Importance")
importances = rf.feature_importances_
top_n = 10
indices = np.argsort(importances)[-top_n:]
fig2, ax2 = plt.subplots()
ax2.barh(range(top_n), importances[indices], align='center')
ax2.set_yticks(range(top_n))
ax2.set_yticklabels([f"Feature {i}" for i in indices])
ax2.set_title("Top 10 Important Features")
st.pyplot(fig2)