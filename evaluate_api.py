import pandas as pd
import requests
import time
import urllib3
# ================= 1. 配置参数 =================
MODEL = "siebert/sentiment-roberta-large-english"
API_URL = f"https://api-inference.huggingface.co/models/{MODEL}"
# 注意：在实际工业项目中，这里需要填入你自己的 Hugging Face Token
headers = {"Authorization": "Bearer hf_NYwRkmD0ovtWGqfoKWOoXpmyYWzPeMDwgf"}

CSV_PATH = "./datasets/imdb_test.csv"

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 【关键点】：这里填入你截图里的 7897 端口
proxies = {
    "http": "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897"
}

def query(payload):
    """向 Hugging Face 服务器发送 HTTP POST 请求（带 Debug 功能）"""
    response = requests.post(
        API_URL,
        headers=headers,
        json=payload,
        proxies=proxies,
        timeout=15,
        verify=False
    )

    # 导师加的 Debug 探针：如果状态码不是 200 (成功)，就打印出真实原因
    if response.status_code != 200:
        print(f"\n[HTTP 报错] 状态码: {response.status_code}")
        print(f"[报错详情]: {response.text}\n")

    return response.json()


# ================= 2. 读取并测试 =================
print("正在通过云端 API 批量测试数据...\n")
df = pd.read_csv(CSV_PATH)
correct = 0

for index, row in df.iterrows():
    text = str(row['text'])
    true_label = int(row['label'])

    # 稍微停顿一下，防止请求过快被服务器拦截
    time.sleep(1)

    # 调用 API
    output = query({"inputs": text})

    # 解析云端返回的 JSON 结果 (通常返回一个列表的列表)
    try:
        best_result = output[0][0]
        pred_label = 1 if 'POSITIVE' in best_result['label'].upper() else 0

        if pred_label == true_label:
            correct += 1

        print(
            f"[{'✅' if pred_label == true_label else '❌'}] 真实:{true_label} | 预测:{pred_label} | 云端置信度: {best_result['score']:.4f}")
    except Exception as e:
        print(f"API 请求出现异常: {output}")

print(f"\nAPI 评估完成！最终准确率: {correct / len(df):.2%}")