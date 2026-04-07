import json
from tqdm import tqdm
from openai import OpenAI
import time
import random
import argparse
def parse_args():
    parser = argparse.ArgumentParser(description='运行模型评估')
    parser.add_argument('--steps', type=int, default=5000, 
                       help='生成的最大token数，默认5000')
    return parser.parse_args()

# 解析参数
args = parse_args()
steps = args.steps  # 获取命令行参数
print('steps',steps)
def answer_question_with_openai(question_data,client,model_name,base_delay=1,max_retries=3):
    # 构造提示词，让模型作为金融理财师来答题

    
    for attempt in range(max_retries):  # +1 包含第一次尝试
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": question_data['instruction']}
                ],
                max_tokens=4000,
                temperature=0.7
            )
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"第{attempt + 1}次API请求出错: {e}")
            
            # 如果是最后一次尝试，直接返回错误
            if attempt == max_retries-1:
                return f"API请求出错: {str(e)}"
            
            # 计算等待时间（指数退避 + 随机抖动）
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            print(f"等待{delay:.2f}秒后重试...")
            time.sleep(delay)


    
    return "所有重试尝试均失败"
def precess_eval(data,client,model_name,index):
    response=answer_question_with_openai(data,client,model_name)
    data['response']=response
    data['index']=index
    return data
# model_name="Qwen3-8B"
# model_name="Qwen3-32B"
# model_name="Fenji_Qwen3-8B-{}".format(steps)
model_name="internlm3-8b-instructs-{}".format(steps)
# if model_name=="Fenji_Qwen3-8B-{}".format(steps):
if model_name=="internlm3-8b-instructs-{}".format(steps):
    # base_url = "http://172.21.11.236:13025/v1"
    # base_url = "http://172.21.11.236:12027/v1"
    base_url="http://172.21.11.213:8005/v1"
else:
    # base_url="http://172.21.11.236:13025/v1"
    base_url="http://172.21.11.213:8005/v1"

client = OpenAI(
    base_url=base_url,  # 您的IP和端口
    api_key="EMPTY" , # vLLM不需要真实API密钥
    timeout=300.0,  # 增加超时到60秒
    max_retries=3  # 增加重试次数
)

import pandas as pd
import os


import json

def read_jsonl_basic(file_path):
    """基础方法：逐行读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                try:
                    item = json.loads(line)
                    data.append(item)
                except json.JSONDecodeError as e:
                    print(f"JSON解析错误: {e}, 行内容: {line[:100]}...")
    return data

# 使用
path = '/trainer_env/classify_and_grading/data/test_dataset_v2.jsonl'
# path = '/trainer_env/classify_and_grading/data/train_dataset_v4_update_merged_clean_for_sft_test.jsonl'
data = read_jsonl_basic(path)
print(f"读取了 {len(data)} 条数据")

result = []
import time
star_time=time.time()

from concurrent.futures import ThreadPoolExecutor, as_completed
with ThreadPoolExecutor(max_workers=300) as executor:
        futures = [executor.submit(precess_eval,a,client,model_name,idx) for idx, a in enumerate(data)]
        try:
                for future in tqdm(as_completed(futures), total=len(futures)):
                    output = future.result()
                    result.append(output)
        except KeyboardInterrupt:
                print("Main process interrupted.")
                print("Eroor",futures)
                executor.shutdown(wait=False)  # 强制关闭所有子进程
                sys.exit(0)

import pickle
print('---------------123------------------')
# print(result)
end_time=time.time()
total_time =end_time-star_time
print(f"总耗时: {total_time:.2f} 秒")
print(len(result))
# print(result)
with open('/trainer_env/classify_and_grading/temp_evaluate_data_3/{}_{}_v8.pkl'.format(model_name,len(result)), 'wb') as f:
    pickle.dump(result, f)

print("\n========== 处理结果统计 ==========")
total = len(result)
success = 0
failed = 0

for item in result:
    # print(item)
    if isinstance(item, dict) and 'response' in item:
        if 'API请求出错:' in item['response']:
            failed += 1
        else:
            success += 1

print(f"总计: {total}")
print(f"成功: {success}")
print(f"失败: {failed}")
print(f"成功率: {success/total*100:.2f}%" if total > 0 else "0%")
