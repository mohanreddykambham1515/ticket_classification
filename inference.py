import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

dataset = load_dataset('banking77')

label_names = dataset['train'].features['label'].names

model_path  = './save_model'

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()

text = 'my card payment failed'


inputs = tokenizer(
    text,
    return_tensors = 'pt',
    truncation = True,
    padding = True,
    max_length = 128
)

with torch.no_grad():
    outputs= model(**inputs)

logits = outputs.logits

prediction = torch.argmax(
    logits,
    dim= -1
).item()

predicted_labelss= label_names[prediction]

print('prediction category')
print(predicted_labelss)