# import lib
import logging
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, EarlyStoppingCallback
import sys
import traceback
import os
import psutil
import numpy as np

# 设置环境变量
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log', mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def log_memory_usage():
    process = psutil.Process(os.getpid())
    logger.info(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")

try:
    # 加载数据集和tokenizer
    dataset = load_dataset("glue", "sst2")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    # 定义标签映射
    label_map = {0: "negative", 1: "positive"}

    # 打印原始数据集信息
    logger.info("\nOriginal dataset structure:")
    logger.info(f"Train features: {dataset['train'].features}")
    logger.info(f"Train columns: {dataset['train'].column_names}")

    # 定义tokenize函数，保留标签
    def tokenize_function(examples):
        tokenized = tokenizer(examples["sentence"], padding="max_length", truncation=True)
        tokenized["labels"] = examples["label"]
        return tokenized

    # tokenize数据集
    tokeized_datasets = dataset.map(tokenize_function, batched=True)
    
    # 打印处理后的数据集信息
    logger.info("\nTokenized dataset structure:")
    logger.info(f"Train features: {tokeized_datasets['train'].features}")
    logger.info(f"Train columns: {tokeized_datasets['train'].column_names}")

    # 设置正确的数据格式
    tokeized_datasets.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    # 显示tokenized后的数据样例
    logger.info("\nTokenized data examples:")
    for i in range(3):
        example = tokeized_datasets['train'][i]
        logger.info(f"\nExample {i+1}:")
        logger.info(f"Input IDs: {example['input_ids'][:10]}... (truncated)")
        logger.info(f"Decoded text: {tokenizer.decode(example['input_ids'], skip_special_tokens=True)}")
        logger.info(f"Label: {example['labels']} ({label_map[example['labels'].item()]})")

    # 使用较小的模型
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    )

    # 定义计算指标的函数
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": (predictions == labels).astype(np.float32).mean().item()}

    # 修改 training_args 配置
    training_args = TrainingArguments(
        output_dir="./output",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        gradient_accumulation_steps=4,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        num_train_epochs=3,
        report_to="none",
        
        # 早停相关配置
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        
        # 内存优化相关配置
        fp16=False,
        optim="adamw_torch",
        gradient_checkpointing=False,
        save_total_limit=1,
        
        # 数据加载优化
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        
        # 其他优化
        max_grad_norm=1.0,
        weight_decay=0.01,
        learning_rate=5e-5,
        warmup_steps=500,
        
        # 日志配置
        logging_steps=50,
        logging_first_step=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokeized_datasets["train"],
        eval_dataset=tokeized_datasets["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    logger.info("Starting training...")
    log_memory_usage()
    trainer.train()
    
    # 保存最终模型
    trainer.save_model("./output")
    # 保存tokenizer
    tokenizer.save_pretrained("./output")
    
    logger.info("Model and tokenizer saved to ./output")

except Exception as e:
    logger.error("An error occurred during training:")
    logger.error(traceback.format_exc())
    raise e

