import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Data Acquisition and Preparation (15 marks)
# Get the file paths
csv_files = ["UNSW-NB15_1.csv", "UNSW-NB15_2.csv", "UNSW-NB15_3.csv", "UNSW-NB15_4.csv"]

# Check if CSV files exist
for file in csv_files:
    if not os.path.exists(file):
        raise FileNotFoundError(f"File {file} not found. Please download from https://research.unsw.edu.au/projects/unsw-nb15-dataset")

# Hardcode feature names since the csv do not have headers.
features = [
    'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes', 'sttl',
    'dttl', 'sloss', 'dloss', 'service', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin',
    'stcpb', 'dtcpb', 'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len', 'Sjit', 'Djit',
    'Stime', 'Ltime', 'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports',
    'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src',
    'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'attack_cat', 'Label'
]

# Load and combine the datasets
print("Loading CSV files...")
dataframes = [pd.read_csv(f, header=None, names=features, low_memory=False) for f in csv_files]
# Combine these CSV files into one dataset using pandas.
data = pd.concat(dataframes, ignore_index=True)
print("Data Loaded:", data.shape)

# Data Acquisition and Preparation (15 marks) -----------------------------------------------------------------------------------
# Clean the data by:
# 1. Drop network identifiers
data.drop(['srcip', 'sport', 'dstip', 'dsport'], axis=1, inplace=True)
# We don't need IP address (source and destination), and the ports (also source and destination)  
# 2. Filling or removing any missing or infinite values.
data['attack_cat'] = data['attack_cat'].replace('', 'Normal').fillna('Normal')
data.replace([np.inf, -np.inf], np.nan, inplace=True)
# 3. Converting any text (categorical) columns into numbers
numeric_cols = [col for col in data.columns if col not in ['proto', 'state', 'service', 'Label', 'attack_cat']]
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')
# All remaining NaN values would just be 0.
data.fillna(0, inplace=True)
# Categorical columns to encode
categorical_cols = ['proto', 'state', 'service']
# We will use ColumnTransformer to scale numeric features and one-hot encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
# Prepare features and targets
X = data.drop(['Label', 'attack_cat'], axis=1)
y_binary = data['Label']
y_multi = data['attack_cat']
# Apply preprocessing (scaling and encoding)
X_scaled = preprocessor.fit_transform(X)
print("Data Preprocessed:", X_scaled.shape)

# Exploratory Data Analysis (15 marks) -----------------------------------------------------------------------------------
# Look at how many normal vs. attack samples are in the dataset.
# Using Binary Class Distribution for this
print("\n=== Binary Class Distribution ===")
plt.figure(figsize=(6, 4))
sns.countplot(x=y_binary)
plt.title("Binary Class Distribution (0=Normal, 1=Attack)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# Check if the dataset is unbalanced (e.g., way more normal than attack samples).
# Count the number of normal and attack samples
class_counts = y_binary.value_counts()
normal_count = class_counts.get(0, 0)  # normal samples
attack_count = class_counts.get(1, 0)  # attack samples
# Calculate percentages
total = normal_count + attack_count
normal_pct = (normal_count / total) * 100
attack_pct = (attack_count / total) * 100
# Print the imbalance dynamically
print(f"Dataset is imbalanced: Normal samples = {normal_count} ({normal_pct:.2f}%), "
      f"Attack samples = {attack_count} ({attack_pct:.2f}%)")

# Plot simple graphs (histograms and boxplots) to understand how features behave.
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
data['dur'].hist(bins=50, log=True)
plt.title('Histogram of Duration (Log Scale)')
plt.xlabel('Duration (seconds)')
plt.ylabel('Frequency (Log)')
# Above is Histogram
# Below is the Box Plot
plt.subplot(1, 2, 2)
sns.boxplot(x='Label', y='sbytes', data=data)
plt.title('Boxplot of Source Bytes by Label')
plt.xlabel('Class (0=Normal, 1=Attack)')
plt.ylabel('Source Bytes')
plt.yscale('log')
plt.tight_layout()
plt.show()

# Binary Classification Model (30 marks) -----------------------------------------------------------------------------------
# Define your target as 0 for normal traffic and 1 for attack traffic.
# This was done already in the section above just so I can visualize the samples in the dataset.

# Split the data into training (70%) and testing (30%) sets.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_binary, test_size=0.3, stratify=y_binary, random_state=42
)

# Made an evluate model function that simply shows the model for us with required metrics.
def evaluate_model(y_true, y_pred, model_name):
    print(f"\n=== {model_name} (Binary) ===")
    # Evaluate the models using simple metrics
    # Accuracy, Precision, Recall, and F1-Score.
    print("Accuracy:", accuracy_score(y_true, y_pred)) # Accuracy
    print("Precision:", precision_score(y_true, y_pred)) # Precision
    print("Recall:", recall_score(y_true, y_pred)) # Recall
    print("F1 Score:", f1_score(y_true, y_pred)) # F1-Score
    plt.figure(figsize=(6, 4))
    # Show confusion matrices to see where models make mistakes.
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

# Train two models (for example, Random Forest and Logistic Regression).
# Logistic Regression
log = LogisticRegression(max_iter=1000, random_state=42)
log.fit(X_train, y_train)
evaluate_model(y_test, log.predict(X_test), "Logistic Regression")

# Random Forest
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
evaluate_model(y_test, rf.predict(X_test), "Random Forest")

# Write a short discussion on which model worked better and why.
print("\nDiscussion: Random Forest performs better than Logistic Regression due to its ability to handle non-linear patterns and feature interactions, achieving higher accuracy and F1-score. Logistic Regression is simpler but less effective for this complex, imbalanced dataset.")

# Multi-class Classification Model (20 marks) -----------------------------------------------------------------------------------
# Use the attack category labels to classify different attack types.
# Line 60 y_multi = data['attack_cat'] y_multi is the attackcat
# Convert the attack category labels into numbers.
le = LabelEncoder()
y_multi_encoded = le.fit_transform(y_multi)
# Train a model like Random Forest or Gradient Boosting for multi-class classification.
# Same thing as previously. Training a Random Forest model for multi-class classification
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_scaled, y_multi_encoded, test_size=0.3, stratify=y_multi_encoded, random_state=42
)
rf_multi = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_multi.fit(X_train_m, y_train_m)
print("\n=== Random Forest Multi-Class ===")
# Evaluate the model with a classification report (precision, recall, F1 for each class).
print(classification_report(y_test_m, rf_multi.predict(X_test_m), target_names=le.classes_))

# Write a short note on how multi-class classification is more challenging than binary classification.
print("\nNote: Multi-class classification is harder than binary due to multiple attack types with overlapping features and severe class imbalance, leading to poor performance on rare classes like Worms and Backdoor.")

# Model Improvement (20 marks) -----------------------------------------------------------------------------------
# Try selecting the most important features before training your model.
# Using the Random Forest Feature importances I choose the top 10 feaetures.
importances = rf.feature_importances_
top_indices = np.argsort(importances)[-10:]  # Top 10 features
X_selected = X_scaled[:, top_indices]
# Split selected features
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_selected, y_binary, test_size=0.3, stratify=y_binary, random_state=42
)

# Perform simple hyperparameter tuning using tools like Grid Search (limit the number of parameters to keep it manageable).
# Used Gridsearch and minimzed the parameters.
param_grid = {"n_estimators": [50, 100], "max_depth": [10, None]}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring="f1")
grid.fit(X_train_s, y_train_s)
print("\n=== Tuned Random Forest (Binary) ===")
print("Best Parameters:", grid.best_params_)
evaluate_model(y_test_s, grid.predict(X_test_s), "Tuned Random Forest")

# XTry an advanced model like XGBoost or a basic Neural Network.
xgb = XGBClassifier(n_estimators=50, random_state=42)
xgb.fit(X_train_s, y_train_s)
evaluate_model(y_test_s, xgb.predict(X_test_s), "XGBoost")

# Compare results with your previous models and write what you learned.
print("\nLearnings: Feature selection and hyperparameter tuning slightly improved model performance. XGBoost performed similarly to or better than Random Forest due to its ability to handle imbalanced data, but gains were small compared to the base Random Forest.")

# Plotting the Features so I can visually see it.
num_features = numeric_cols
cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
all_features = np.concatenate([num_features, cat_features])
plt.figure(figsize=(8, 4))
sns.barplot(x=importances[top_indices], y=all_features[top_indices])
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

print("\nPipeline complete.")