import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib

def main():
    print("--- Loading dataset ---")
    df = pd.read_csv("loan_approval_dataset.csv")
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    print("Columns loaded:", df.columns.tolist())
    
    # Drop loan_id if exists
    if 'loan_id' in df.columns:
        df = df.drop(columns=['loan_id'])
        
    print("--- Encoding categorical fields ---")
    # Clean text values and map to integers
    df['education'] = df['education'].str.strip().map({'Not Graduate': 0, 'Graduate': 1})
    df['self_employed'] = df['self_employed'].str.strip().map({'No': 0, 'Yes': 1})
    df['loan_status'] = df['loan_status'].str.strip().map({'Rejected': 0, 'Approved': 1})
    
    print("--- Engineering features ---")
    # Movable Assets: bank asset + luxury asset
    df['Movable_assets'] = df['bank_asset_value'] + df['luxury_assets_value']
    
    # Immovable Assets: residential asset + commercial asset
    df['Immovable_assets'] = df['residential_assets_value'] + df['commercial_assets_value']
    
    # Drop raw asset columns
    df = df.drop(columns=['bank_asset_value', 'luxury_assets_value', 'residential_assets_value', 'commercial_assets_value'])
    
    print("Processed DataFrame columns:")
    print(df.head(2))
    
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Define columns to scale (all except education and self_employed)
    numerical_cols_to_scale = [
        'no_of_dependents', 
        'income_annum', 
        'loan_amount', 
        'loan_term', 
        'cibil_score', 
        'Movable_assets', 
        'Immovable_assets'
    ]
    
    print("--- Creating preprocessing ColumnTransformer ---")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num_scaler', StandardScaler(), numerical_cols_to_scale)
        ],
        remainder='passthrough'
    )
    
    print("--- Training Tuned Random Forest Classifier ---")
    model_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(max_depth=20, n_estimators=50, random_state=42))
    ])
    model_rf.fit(X_train, y_train)
    
    # Evaluate Random Forest
    y_pred_rf = model_rf.predict(X_test)
    y_proba_rf = model_rf.predict_proba(X_test)[:, 1]
    print("\n=== Random Forest Results ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_rf))
    print("AUC-ROC:", roc_auc_score(y_test, y_proba_rf))
    print(classification_report(y_test, y_pred_rf))
    
    print("--- Training Tuned Decision Tree Classifier ---")
    model_dt = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(max_depth=20, min_samples_leaf=1, min_samples_split=2, random_state=42))
    ])
    model_dt.fit(X_train, y_train)
    
    # Evaluate Decision Tree
    y_pred_dt = model_dt.predict(X_test)
    y_proba_dt = model_dt.predict_proba(X_test)[:, 1]
    print("\n=== Decision Tree Results ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_dt))
    print("AUC-ROC:", roc_auc_score(y_test, y_proba_dt))
    print(classification_report(y_test, y_pred_dt))
    
    # Save the models
    print("\n--- Saving models ---")
    joblib.dump(model_rf, 'model_rf.joblib')
    joblib.dump(model_dt, 'model_dt.joblib')
    print("Successfully saved model_rf.joblib and model_dt.joblib!")

if __name__ == "__main__":
    main()
