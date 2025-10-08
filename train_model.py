import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Step 1: Dataset ko load karein
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'WA_Fn-UseC_-Telco-Customer-Churn.csv' not found.")
    print("Please download the dataset and place it in the same folder.")
    exit()

# Step 2: Data ko saaf karein
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df = df.drop('customerID', axis=1)
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# Step 3: Features (X) aur Target (y) ko alag karein
X = df.drop('Churn', axis=1)
y = df['Churn']

# Step 4: Numerical aur Categorical columns ko pehchanein
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# Step 5: Preprocessing ke steps define karein
numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', drop='first')

# Dono transformers ko ColumnTransformer se jodein
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)])

# Step 6: Final model pipeline banayein
model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                 ('classifier', LogisticRegression(max_iter=1000))])

# Step 7: Data ko training aur testing ke liye baatein
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Model ko train karein
print("Training the model...")
model_pipeline.fit(X_train, y_train)
print("Model training complete.")

# Step 9: Trained pipeline ko file mein save karein
joblib.dump(model_pipeline, 'churn_model.joblib')

print("\nModel pipeline saved successfully as 'churn_model.joblib'!")