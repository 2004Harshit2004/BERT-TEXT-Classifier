from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import torch.nn.functional as F

# 1. Define the Request Structure
class TweetRequest(BaseModel):
    text: str

# 2. Initialize the App
app = FastAPI(title="Tweet Topic Classifier API")

# 3. Load Model & Tokenizer (Global Variables)
MODEL_PATH = "./MyBERTModel"  
id2label = {0: "tweet is about World", 1: "tweet is about Sports", 2: "tweet is about Business", 3: "tweet is about Sci/Tech"}

print("Loading Model...")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()
print("Model Loaded!")

# 4. The Prediction Endpoint
@app.post("/predict")
def predict_topic(request: TweetRequest):
    try:
        inputs = tokenizer(
            request.text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        )
        
        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Postprocess (Get Probabilities)
        probs = F.softmax(logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)
        
        return {
            "topic": id2label[predicted_class.item()],
            "confidence": float(confidence.item()),
            "probabilities": {
                id2label[i]: float(probs[0][i]) for i in range(4)
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def home():
    return {"message": "Tweet Classification API is running"}