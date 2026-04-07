import requests
import json

# 配置服务地址，因为使用了 --network host，直接用 localhost
url = "http://localhost:8006/retrieve"

# 构造请求数据
# 根据你的 QueryRequest 模型，queries 是一个列表
payload = {
    "queries": ["Horatio Hale"],
    "topk": 5,               # 可选，不填则使用服务端默认值
    "return_scores": True    # 可选，是否返回分数
}

try:
    # 发送 POST 请求
    response = requests.post(url, json=payload)
    
    # 检查状态码
    if response.status_code == 200:
        result = response.json()
        print("检索成功！结果如下：")
        # 美化输出 JSON
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"请求失败，状态码: {response.status_code}")
        print(response.text)

except Exception as e:
    print(f"发生错误: {e}")

