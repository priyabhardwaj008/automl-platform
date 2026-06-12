from fastapi import APIRouter, UploadFile, File, Form
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pandas as pd
import joblib
import os

router = APIRouter()
@router.post("/train")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form(...)
):

    df = pd.read_csv(file.file)

    print(df.head())
    print(df.columns.tolist())

    df.columns = df.columns.str.strip()

    if target_column not in df.columns:
        return {
            "error": "Target column not found",
            "available_columns": df.columns.tolist()
        }

    df = df.dropna()

    for col in df.select_dtypes(include=["object"]).columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier()

    import os

    model.fit(X_train, y_train)

# Create models folder automatically
    os.makedirs("models", exist_ok=True)

# Save trained model
    joblib.dump(model, "models/best_model.pkl")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return {
        "target_column": target_column,
        "accuracy": round(float(accuracy), 4)
    }