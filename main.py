from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

# Initialize app
app = FastAPI(title="SPAMSHIELD API")

# Load trained model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Request body format
class Message(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "SPAMSHIELD API is running"}

@app.post("/predict")
def predict(message: Message):
    transformed = vectorizer.transform([message.text])
    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed)[0][1]

    result = "Spam" if prediction == 1 else "Not Spam"

    return {
        "prediction": result,
        "confidence": round(float(probability), 2)
    }

# 👇 ADD THIS AT THE BOTTOM
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)