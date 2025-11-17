from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, EarlyStoppingCallback
from datasets import Dataset, DatasetDict
import json
import logging
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

import os
# 设置环境变量
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_translated_dataset():
    # 只加载训练数据
    train_data = json.load(open('translated_train_fianl.json', 'r', encoding='utf-8'))
    
    # 从训练数据中分割出验证集
    train_sentences = train_data['sentence']
    train_labels = train_data['label']
    
    # 使用 train_test_split 分割数据
    train_sentences, val_sentences, train_labels, val_labels = train_test_split(
        train_sentences, train_labels, test_size=0.1, random_state=42
    )
    
    # 创建数据集字典
    dataset_dict = DatasetDict({
        'train': Dataset.from_dict({
            'sentence': train_sentences,
            'label': train_labels
        }),
        'validation': Dataset.from_dict({
            'sentence': val_sentences,
            'label': val_labels
        })
    })
    
    logger.info(f"Train set size: {len(train_sentences)}")
    logger.info(f"Validation set size: {len(val_sentences)}")
    
    return dataset_dict

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    # 添加内存监控
    import psutil
    def log_memory_usage():
        process = psutil.Process()
        memory_info = process.memory_info()
        logger.info(f"Memory usage: {memory_info.rss / 1024 / 1024:.2f} MB")
    
    # 在关键点记录内存
    log_memory_usage()
    
    # 加载数据集
    dataset = load_translated_dataset()
    logger.info("Dataset loaded successfully")
    
    # 加载中文预训练模型和分词器
    model_name = "bert-base-chinese"  # 或其他中文模型
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2
    )
    
    # 数据预处理
    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["sentence"],
            padding="max_length",
            truncation=True,
            max_length=128
        )
        # 确保包含标签
        tokenized["labels"] = examples["label"]
        return tokenized
    
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    # 训练参数
    training_args = TrainingArguments(
        # 减小批量大小
        per_device_train_batch_size=32,  # 从32降到16
        per_device_eval_batch_size=64,   # 从64降到32
        
        # 增加梯度累积
        gradient_accumulation_steps=4,   # 从4增加到8
        
        # 启用梯度检查点
        gradient_checkpointing=True,     # 开启以节省内存
        
        # 减少数据加载器的工作进程
        dataloader_num_workers=2,        # 从4降到2
        
        # 其他参数保持不变
        output_dir="./output-cn",
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        num_train_epochs=3,
        
        # 保持早停机制
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        
        # 内存优化相关配置
        fp16=False,
        optim="adamw_torch",
        save_total_limit=1,
        
        # 日志配置
        logging_steps=50,
        logging_first_step=True,
    )
    
    # 创建trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # 开始训练
    logger.info("Starting training...")
    trainer.train()
    
    # 保存最终模型
    trainer.save_model("./output-cn")
    tokenizer.save_pretrained("./output-cn")
    
    # 评估最终模型
    final_metrics = trainer.evaluate()
    logger.info(f"Final evaluation metrics: {final_metrics}")

if __name__ == "__main__":
    main() 