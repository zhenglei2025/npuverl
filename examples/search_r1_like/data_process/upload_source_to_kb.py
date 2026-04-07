import time

import requests
import json
from datetime import datetime
from datetime import datetime
import pandas as pd
import openpyxl
import time
import uuid

def create_conversation(app_id, token, conversation_title, user_id, ins_id_cd, type_value):
    """
    创建会话的HTTP请求

    Args:
        app_id (str): 应用Id
        token (str): 访问token
        conversation_title (str): 会话标题
        user_id (str): 用户Id
        ins_id_cd (str): 用户所属机构
        type_value (str): 会话类型

    Returns:
        dict: 响应结果
    """

    # 构造请求URL（请替换为实际的API地址）
    url = "http://172.21.230.114:3000/iqas/ws/chat"  # 请替换为实际API地址

    # 构造请求报文
    payload = {"cmd": "createConversation", "appId": app_id, "token": token,
        "data": {"conversationTitle": conversation_title, "userId": user_id, "insIdCd": ins_id_cd, "type": type_value}}

    # 设置请求头
    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    try:
        # 发送POST请求
        response = requests.post(url=url, data=json.dumps(payload), headers=headers, timeout=30)

        # 检查响应状态
        response.raise_for_status()

        # 返回JSON响应
        return response.json()

    except requests.exceptions.RequestException as e:
        print(f"请求异常: {e}")
        return {"error": str(e)}
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        return {"error": "响应数据格式错误"}


def chat(app_id, token, conversation_id, user_id, ins_id_cd, query):
    # 构造请求URL（请替换为实际的API地址）
    url = "http://172.21.230.114:3000/iqas/ws/chat"  # 请替换为实际API地址

    # 构造请求报文
    payload = {"cmd": "interaction", "appId": app_id, "token": token,
        "data": {"conversationId": conversation_id, "userId": user_id, "insIdCd": ins_id_cd, "reqContent": query

        }}

    # 设置请求头
    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    try:
        # 发送POST请求
        response = requests.post(url=url, data=json.dumps(payload), headers=headers, timeout=30, stream=True)

        # 检查响应状态
        response.raise_for_status()

        final_result = ""

        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode('utf-8')
            final_result += json.loads(line_str)['data']['responseMessage']

        # 返回JSON响应
        return final_result

    except requests.exceptions.RequestException as e:
        print(f"请求异常: {e}")
        raise Exception(e)
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        raise  Exception(e)



def create_knowledge_book(app_id, token, req_id, kb_id, src_nm, src_desc, chunk_type, src_url=None):
    """
    创建知识簿的HTTP请求

    Args:
        app_id (str): 应用Id
        token (str): 访问token
        kb_id (str): 知识库Id
        src_nm (str): 知识簿名称（不超过100个字符）
        src_desc (str): 知识簿描述（不超过500个字符）
        chunk_type (str): 知识chunk类型（1-QA对，2-非结构化数据）
        src_url (str, optional): 知识源url地址（不超过500个字符）

    Returns:
        dict: 响应结果
    """

    # 构造请求URL
    url = "http://172.21.234.14:3000/iqas/ws/chat"

    # 构造请求报文
    payload = {
        "cmd": "srcAction",
        "appId": app_id,
        "token": token,
        "reqId": req_id,

        "data": {
            "operType": "create",
            "kbId": kb_id,
            "srcNm": src_nm,
            "srcDesc": src_desc,
            "chunkType": chunk_type
        }
    }

    # src_url是可选字段，如果有值则添加
    if src_url:
        payload["data"]["srcUrl"] = src_url

    # 设置请求头
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    try:
        # 发送POST请求
        print(f"data: {json.dumps(payload)}")
        response = requests.post(url=url, data=json.dumps(payload), headers=headers, timeout=30)

        # 检查响应状态
        response.raise_for_status()

        # 返回JSON响应
        return response.json()

    except requests.exceptions.RequestException as e:
        print(f"请求异常: {e}")
        return {"error": str(e)}
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        return {"error": "响应数据格式错误"}


def upload_wiki_chunks_with_retry(app_id, token, kb_id, src_id, file_path, max_retries=3):
    """
    带重试机制的上传函数

    Args:
        app_id (str): 应用Id
        token (str): 访问token
        kb_id (str): 知识库Id
        src_id (str): 知识簿Id
        file_path (str): wiki-18.jsonl文件路径
        max_retries (int): 最大重试次数，默认3次

    Returns:
        dict: 上传统计结果
    """

    # 设置请求头
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    # 统计变量
    total_count = 0
    success_count = 0
    fail_count = 0
    failed_items = []

    try:
        # 读取jsonl文件
        with open(file_path, 'r', encoding='utf-8') as f:
            print(f"开始读取文件: {file_path}")

            for line_num, line in enumerate(f, 1):
                try:
                    # 解析JSON行
                    data = json.loads(line.strip())

                    # 提取字段
                    chunk_id = data.get('id', '')
                    chunk_content = data.get('contents', '')

                    # 检查content是否超过4096字符
                    if len(chunk_content) > 4096:
                        print(f"警告: 第{line_num}行内容超过4096字符，skip")
                        continue

                    # 重试机制
                    retry_count = 0
                    success = False

                    while retry_count < max_retries and not success:
                        try:
                            # 构造请求报文
                            payload = {
                                "cmd": "chunkAction",
                                "appId": app_id,
                                "token": token,
                                "reqId": str(uuid.uuid4()).replace('-', '')[:32],
                                "data": {
                                    "operType": "add",
                                    "kbId": kb_id,
                                    "srcId": src_id,
                                    "chunkContent": chunk_content
                                }
                            }

                            # 发送请求
                            response = requests.post(url=url, data=json.dumps(payload), headers=headers, timeout=30)
                            response.raise_for_status()

                            # 解析响应
                            result = response.json()
                            if result.get('msg', ' ') != '成功':
                                raise Exception(f"upload fail: {result}")
                            else:
                                success = True
                                success_count += 1

                                print(f"成功上传第{line_num}行")

                        except Exception as e:
                            print(f"error {e}")
                            retry_count += 1
                            if retry_count < max_retries:
                                print(f"第{line_num}行上传失败，第{retry_count}次重试...")
                                time.sleep(1)  # 重试前等待1秒
                            else:
                                raise e

                    total_count += 1

                except Exception as e:
                    print(f"第{line_num}行最终上传失败: {e}")
                    fail_count += 1
                    failed_items.append(line)

        # 返回统计结果
        result = {
            "total_processed": total_count + fail_count,
            "success_count": success_count,
            "fail_count": fail_count,
            "failed_items": failed_items
        }

        print(f"\n上传完成!")
        print(f"总计处理: {total_count + fail_count}条")
        print(f"成功: {success_count}条")
        print(f"失败: {fail_count}条")

        return result

    except FileNotFoundError:
        print(f"文件不存在: {file_path}")
        return {"error": "文件不存在"}
    except Exception as e:
        print(f"处理过程异常: {e}")
        return {"error": str(e)}


# 使用示例
if __name__ == "__main__":
    # 配置参数
    APP_ID = "app000192"  # 替换为实际的appId
    TOKEN = "47FA9D1DA4B94F0CA7AB55223B39419D"  # 替换为实际的token
    KB_ID = "kb000286"
    req_id = uuid.uuid4().hex
    url = "http://172.21.234.14:3000/iqas/ws/chat"

    # result = create_knowledge_book(
    #     app_id=APP_ID,           # 替换为实际的应用Id
    #     token=TOKEN,             # 替换为实际的访问token
    #     req_id=req_id,
    #     kb_id=KB_ID,       # 知识库Id
    #     src_nm="english wikipedia",            # 知识簿名称
    #     src_desc="english wikipedia, include first paragraph information",  # 知识簿描述
    #     chunk_type="2",                 # 非结构化数据
    #     src_url="https://en.wikipedia.org"  # 知识源URL（可选）
    # )
    # print(result)

    SRC_ID = "src2026022613468282"
    FILE_PATH = "/home/bkgbspas/ruoyu/create_kb/wiki-18-fix.jsonl"
    FAIL_UPLOAD_FILE = "/home/bkgbspas/ruoyu/create_kb/failed_upload.jsonl"
    result = upload_wiki_chunks_with_retry(
        app_id=APP_ID,
        token=TOKEN,
        kb_id=KB_ID,
        src_id=SRC_ID,
        file_path=FILE_PATH,
        max_retries=3
    )
    # 打印详细结果
    print("\n详细结果:")
    if len(result["failed_items"]) > 0:
        with open(FAIL_UPLOAD_FILE, 'w', encoding='utf-8') as f_out:
            for data in result["failed_items"]:
                f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

    # print(json.dumps(result, indent=2, ensure_ascii=False))
