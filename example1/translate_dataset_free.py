from datasets import load_dataset
from googletrans import Translator
import time
import json
from tqdm import tqdm
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def translate_dataset():
    # 加载数据集
    dataset = load_dataset("glue", "sst2")
    translator = Translator()
    
    # 创建翻译后的数据存储
    translated_data = {
        "train": {"sentence": [], "label": []},
        "validation": {"sentence": [], "label": []}
    }
    
    # 翻译函数
    def translate_text(texts, batch_size=32):
        """批量翻译文本"""
        results = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Translating batch"):
            batch = texts[i:i + batch_size]
            for text in batch:
                try:
                    time.sleep(1)
                    result = translator.translate(text, dest='zh-cn', src='en')
                    results.append(result.text)  # 只保存翻译后的文本
                except Exception as e:
                    logger.warning(f"Translation failed: {str(e)}")
                    results.append(text)
        return results
    
    # 定义标签映射
    label_map = {0: "negative", 1: "positive"}
    
    # 处理每个数据集分割
    batch_size = 32
    for split in ['train', 'validation']:
        logger.info(f"Processing {split} set...")
        sentences = dataset[split]['sentence']
        labels = dataset[split]['label']
        
        # 添加总体进度条
        for i in tqdm(range(0, len(sentences), batch_size), desc=f"Processing {split} set"):
            batch_sentences = sentences[i:i + batch_size]
            batch_labels = labels[i:i + batch_size]
            
            translated = translate_text(batch_sentences)
            translated_data[split]["sentence"].extend(translated)  # 这里已经是文本字符串了
            translated_data[split]["label"].extend(batch_labels)
            
            # 预览翻译结果（每个批次显示第一条）
            logger.info("\n=== Translation Preview ===")
            logger.info(f"Original: {batch_sentences[0]}")
            logger.info(f"Translated: {translated[0]}")
            logger.info(f"Label: {batch_labels[0]} ({label_map[batch_labels[0]]})")
            logger.info("========================\n")
            
            # 每32条（一个批次）就保存一次
            logger.info(f"Saving checkpoint at {i} examples...")
            with open(f'translated_{split}_latest.json', 'w', encoding='utf-8') as f:
                json.dump(translated_data[split], f, ensure_ascii=False, indent=2)
        
        # 保存最终结果
        with open(f'translated_{split}_final.json', 'w', encoding='utf-8') as f:
            json.dump(translated_data[split], f, ensure_ascii=False, indent=2)

    logger.info("Translation completed!")
    return translated_data

# 加载翻译后的数据集
def load_translated_dataset():
    from datasets import Dataset, DatasetDict
    
    # 加载保存的翻译文件
    train_data = json.load(open('translated_train_final.json', 'r', encoding='utf-8'))
    val_data = json.load(open('translated_validation_final.json', 'r', encoding='utf-8'))
    
    # 创建数据集
    dataset_dict = DatasetDict({
        'train': Dataset.from_dict(train_data),
        'validation': Dataset.from_dict(val_data)
    })
    
    return dataset_dict

# 添加简单的数据质量检查
def check_translated_data(dataset):
    # 检查是否有空值
    empty_count = sum(1 for text in dataset["train"]["sentence"] if not text.strip())
    logger.info(f"Empty translations: {empty_count}")
    
    # 检查中文字符比例
    def count_chinese_chars(text):
        return len([c for c in text if '\u4e00' <= c <= '\u9fff'])
    
    chinese_ratio = [count_chinese_chars(text)/len(text) for text in dataset["train"]["sentence"]]
    avg_ratio = sum(chinese_ratio)/len(chinese_ratio)
    logger.info(f"Average Chinese character ratio: {avg_ratio:.2f}")

if __name__ == "__main__":
    translate_dataset() 