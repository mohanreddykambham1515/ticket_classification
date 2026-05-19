import torch
from transformers import(
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import accuracy_score
from  datasets import load_dataset
import numpy as np


dataset = load_dataset('banking77')

train_dataset = dataset['train'].shuffle(seed=42).select(range(2000))
test_dataset = dataset['test'].shuffle(seed=42).select(range(500))


model_name= 'bert-base-uncased'



tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenizer_function(example):
    return tokenizer(
        example['text'],
        truncation = True,
        max_length = 128,
        padding = 'max_length'
    )

tokenized_train = train_dataset.map(
    tokenizer_function,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenizer_function,
    batched=True
)

tokenized_train = tokenized_train.remove_columns(['text'])
tokenized_test = tokenized_test.remove_columns(['text'])

tokenized_train.set_format('torch')
tokenized_test.set_format('torch')



model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=77


)

def compute_metrics(eval_pred):
    logits ,labels = eval_pred
    prediction = np.argmax(logits,axis=1)
    accuracy= accuracy_score(labels,prediction)

    return {
        'accuracy': accuracy
    }

training_args = TrainingArguments(
    output_dir = './bert-base',
    evaluation_strategy = 'epoch',
    save_strategy = 'epoch',
    learning_rate = 2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs = 1,
    logging_steps = 20,
    
)

trainer = Trainer(
    model =model,
    args = training_args,
    train_dataset = tokenized_train,
    compute_metrics = compute_metrics,
    tokenizer = tokenizer,
    eval_dataset=tokenized_test

)

trainer.train()

path_name = './save_model'

model.save_pretrained(path_name)
tokenizer.save_pretrained(path_name)

