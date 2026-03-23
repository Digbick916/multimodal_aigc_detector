import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
import pandas as pd
from transformers import BertForSequenceClassification, Trainer, TrainingArguments, BertTokenizer
from sklearn.model_selection import train_test_split
import torch
bert="D:\\Projects\\.cache\\models\\google-bert\\bert-base-multilingual-uncased"

model = BertForSequenceClassification.from_pretrained(bert)
tokenizer = BertTokenizer.from_pretrained(bert)

data = pd.read_csv("text/data.csv")
texts = data["content"].tolist()
labels = data["label"].tolist()
print(type(texts))
print(type(labels))

# 数据预处理
encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)


# 创建数据集
class Dataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# 拆分数据集
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2
)

train_encodings = tokenizer(train_texts, truncation=True, padding=True)
val_encodings = tokenizer(val_texts, truncation=True, padding=True)

train_dataset = Dataset(train_encodings, train_labels)
val_dataset = Dataset(val_encodings, val_labels)

# 微调配置
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
)

# 训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()
