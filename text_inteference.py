from transformers import BertForSequenceClassification, BertTokenizer, BertPreTrainedModel
import torch
bert="./bert-base-multilingual-uncased"

class BertInterface:
    def __init__(self):
        self.model = BertForSequenceClassification.from_pretrained("./results/checkpoint-4245")
        self.tokenizer = BertTokenizer.from_pretrained(bert)
        self.model.eval()
    def predict(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        # 获取预测结果
        logits = outputs.logits
        predictions = torch.softmax(logits, dim=-1)  # 转换为概率
        predicted_class = torch.argmax(predictions, dim=-1).item()

        # 输出结果
        class_names = ["不是诈骗", "疑似诈骗"]
        print(f"文本: {text}")
        print(f"预测类别: {class_names[predicted_class]}")
        print(f"概率分布: {predictions.numpy()}")
        return {
            "output_content": predicted_class,
            "probability": predictions.numpy()
        }

if __name__=="__main__":
    app = BertInterface()
    text = input()
    app.predict(text)