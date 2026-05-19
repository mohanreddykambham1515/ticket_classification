import torch
from datasets import load_dataset

from fastapi import FastAPI

from pydantic import BaseModel

from transformers import(
    AutoTokenizer,
    AutoModelForSequenceClassification
)

app = FastAPI()

dataset = load_dataset('banking77')

label_names = dataset['train'].features['label'].names

model_path= './save_model'

tokenizer = AutoTokenizer.from_pretrained(model_path)
model= AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()

class TicketRequest(BaseModel):
    text:str


@app.get('/')
def home():
    return {
        'message': 'customer support api running'
    }
@app.post('/predict')

def predict(ticket:TicketRequest):
    inputs = tokenizer(
        ticket.text,
        return_tensors = 'pt',
        padding = True,
        truncation = True,
        max_length= 128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    prediction = torch.argmax(
        logits,
        dim= -1
    ).item()

    predicted_label = label_names[prediction]

    probabilities = torch.softmax(
        logits,
        dim = -1

    )
    confidence = probabilities[0][prediction].item()
    return{
        'ticket':ticket.text,
        'predicted_category':predicted_label,
        'confidence_score':round(confidence,4)
    }
