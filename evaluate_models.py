import pandas as pd
from transformers import pipeline
from tqdm import tqdm  # 进度条工具，pip install tqdm


def evaluate(model_name, csv_path):
    # 1. 加载模型
    print(f"正在加载模型: {model_name}...")
    classifier = pipeline("sentiment-analysis", model=model_name)

    # 2. 读取数据
    df = pd.read_csv(csv_path)
    correct = 0
    total = len(df)

    print("开始批量评估...")
    # 3. 循环预测
    for index, row in tqdm(df.iterrows(), total=total):
        result = classifier(row['text'])[0]

        # 转换逻辑：有的模型输出 'POSITIVE'/'NEGATIVE'，有的输出 'LABEL_1'/'LABEL_0'
        # 将其统一映射为 1 和 0
        prediction = 1 if 'POSITIVE' in result['label'].upper() or '1' in result['label'] else 0

        if prediction == row['label']:
            correct += 1

    # 4. 计算并显示结果
    accuracy = correct / total
    print(f"\n模型: {model_name}")
    print(f"最终准确率: {accuracy:.2%}")
    return accuracy


# --- 执行测试 ---
if __name__ == "__main__":
    MY_MODEL = "siebert/sentiment-roberta-large-english"
    DATA_PATH = "datasets/imdb_test.csv"

    evaluate(MY_MODEL, DATA_PATH)