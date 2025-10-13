import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# -----------------------------
# Step 1: Load CSVs
# -----------------------------
print("[*] Loading CSV files...")
benign_file = "analysis/csv/benign_sample.csv"
malicious_file = "analysis/csv/malicious.csv"

df_benign = pd.read_csv(benign_file)
df_malicious = pd.read_csv(malicious_file)

# Add label column: 0 = benign, 1 = malicious
df_benign['label'] = 0
df_malicious['label'] = 1

# Merge datasets
df = pd.concat([df_benign, df_malicious], ignore_index=True)
print(f"[+] Merged dataset rows: {len(df)}")

# -----------------------------
# Step 2: Encode categorical columns
# -----------------------------
le_proto = LabelEncoder()
le_src = LabelEncoder()
le_dst = LabelEncoder()

df["Proto"] = le_proto.fit_transform(df["Proto"].astype(str))
df["Src"] = le_src.fit_transform(df["Src"].astype(str))
df["Dst"] = le_dst.fit_transform(df["Dst"].astype(str))

# -----------------------------
# Step 3: Save encoders
# -----------------------------
os.makedirs("analysis", exist_ok=True)
joblib.dump(le_proto, "analysis/le_proto.pkl")
joblib.dump(le_src, "analysis/le_src.pkl")
joblib.dump(le_dst, "analysis/le_dst.pkl")
print("[+] Saved label encoders to 'analysis/'")

# -----------------------------
# Step 4: Prepare features
# -----------------------------
drop_cols = ["Timestamp", "Info", "label"]
X = df.drop(columns=drop_cols, errors="ignore")
y = df['label']

# Convert all remaining columns to numeric
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0)

# -----------------------------
# Step 5: Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("[*] Training Random Forest...")

# -----------------------------
# Step 6: Train model
# -----------------------------
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)

# -----------------------------
# Step 7: Evaluate
# -----------------------------
y_pred = rf.predict(X_test)
print("\n✅ Model Evaluation:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -----------------------------
# Step 8: Save model
# -----------------------------
joblib.dump(rf, "analysis/rf_model.pkl")
print("[+] Trained Random Forest model saved as 'analysis/rf_model.pkl'")
