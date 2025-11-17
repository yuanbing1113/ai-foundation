# ai-foundation


#### Example 1 - Hugging Face + PyTorch base on bert-base-uncased, it include train, fine-tune, inference and deploy

##### Envrionment - Python3.11, Hugging Face, Torch
```
# Python mirror --index-url https://mirrors.sustech.edu.cn/pypi/web/simple
# Install PyTorch (CPU version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install Hugging Face libs
pip install transformers datasets accelerate onnxruntime fastapi uvicorn

# Install with requirements.txt file
pip install -r requirements.txt --index-url https://download.pytorch.org/whl
/cpu
```

###### Text classification Dataset (Stanford Sentiment Treebank 2) 二分类任务 (Positive / Negative)

> " This movie is fantastic! "  -> 1 (Positive)
> " The plot was dull and predictable. " -> 0 (Negative)

