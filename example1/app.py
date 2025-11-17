from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

app = FastAPI()

# 检查模型文件是否存在
if not os.path.exists("./output/config.json"):
    raise RuntimeError("Model files not found in ./output. Please train the model first.")

try:
    # 加载模型和tokenizer（从同一个目录）
    tokenizer = AutoTokenizer.from_pretrained("./output")
    model = AutoModelForSequenceClassification.from_pretrained("./output")
    model.eval()  # 设置为评估模式
except Exception as e:
    raise RuntimeError(f"Error loading model: {str(e)}")

class TextInput(BaseModel):
    text: str

@app.post("/predict")
async def predict(input_data: TextInput):
    try:
        # 对输入文本进行处理
        inputs = tokenizer(
            input_data.text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        
        # 进行预测
        with torch.no_grad():
            outputs = model(**inputs)
        
        # 获取预测结果
        prediction = torch.argmax(outputs.logits).item()
        label_map = {0: "negative", 1: "positive"}
        
        return {
            "text": input_data.text,
            "label": label_map[prediction],
            "label_id": prediction,
            "confidence": torch.softmax(outputs.logits, dim=1)[0][prediction].item()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None
    }