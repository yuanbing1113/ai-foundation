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

    def tokenize_function(example):
        return tokenizer(example["sentence"], padding="max_length", truncation=True)

    tokeized_datasets = dataset.map(tokenize_function, batched=True)
    tokeized_datasets.set_format("torch")

    # 记录初始内存使用
    log_memory_usage()
    logger.info(f"Container CPU count: {os.cpu_count()}")
    logger.info(f"Available memory: {psutil.virtual_memory().available / 1024 / 1024:.2f} MB")
    
    # 记录系统信息
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # 记录数据集信息和样例
    logger.info(f"Dataset size - Train: {len(tokeized_datasets['train'])}, Val: {len(tokeized_datasets['validation'])}")
    
    # 定义标签映射
    label_map = {0: 'negative', 1: 'positive'}
    
    # 显示原始数据样例
    logger.info("\nOriginal data examples:")
    for i in range(3):
        example = dataset['train'][i]
        label = example['label']
        logger.info(f"\nExample {i+1}:")
        logger.info(f"Sentence: {example['sentence']}")
        logger.info(f"Label: {label} ({label_map[label]})")
    
    # 显示tokenized后的数据样例
    logger.info("\nTokenized data examples:")
    for i in range(3):
        example = tokeized_datasets['train'][i]
        label_int = example['label'].item()
        logger.info(f"\nExample {i+1}:")
        logger.info(f"Input IDs: {example['input_ids'][:10]}... (truncated)")
        logger.info(f"Decoded text: {tokenizer.decode(example['input_ids'], skip_special_tokens=True)}")
        logger.info(f"Label: {label_int} ({label_map[label_int]})")

    # 使用较小的模型
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    )

    # 修改 training_args 配置以优化内存使用
    training_args = TrainingArguments(
        output_dir="./output",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        eval_strategy="steps",    # 必须设置为 steps 才能进行评估
        eval_steps=500,
        save_steps=500,
        num_train_epochs=3,
        report_to="none",
        
        # 早停相关配置
        load_best_model_at_end=True,   # 必须为True才能使用早停
        metric_for_best_model="accuracy",  # 使用准确率作为评估指标
        greater_is_better=True,        # 指标越大越好
        
        # 内存优化相关配置
        fp16=False,
        optim="adamw_torch",
        gradient_checkpointing=True,
        save_total_limit=1,
        
        # 减少日志频率
        logging_steps=100,
        logging_first_step=True,
        
        # 数据加载优化
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        
        # 其他优化
        max_grad_norm=1.0,
        weight_decay=0.01,
        learning_rate=5e-5,
        warmup_steps=500,
    )
    # 定义计算指标的函数
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": (predictions == labels).astype(np.float32).mean().item()}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokeized_datasets["train"].select(range(1000)),
        eval_dataset=tokeized_datasets["validation"].select(range(100)),
        compute_metrics=compute_metrics,  # 添加计算指标的函数
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    logger.info("Starting training...")
    log_memory_usage()
    trainer.train()
    log_memory_usage()
    logger.info("Training completed successfully!")

except Exception as e:
    logger.error("An error occurred during training:")
    logger.error(traceback.format_exc())
    raise e

