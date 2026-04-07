import json
import os
import time
from tantivy import SchemaBuilder, Index, Document

# --- 配置区 ---
JSONL_FILE = "/trainer_env/ruoyu/data/search_engine/wiki-18-fix.jsonl"
INDEX_PATH = "/trainer_env/ruoyu/data/search_engine/wiki-18-fix-index"
# 英文分词由 Rust 核心完成，内存预算可以给得更大
MEMORY_BUDGET = 10_000_000_000  # 10GB
BATCH_SIZE = 10000 # 纯英文处理极快，批次可以加大
NUM_THREAD = 8


def build_english_index():
    # 1. 定义 Schema (仅保留 contents)
    builder = SchemaBuilder()
    # 使用 "en_stem" 模式进行词干提取，提高搜索召回率
    builder.add_text_field("contents", stored=True, tokenizer_name="en_stem")
    schema = builder.build()

    if not os.path.exists(INDEX_PATH):
        os.makedirs(INDEX_PATH)

    index = Index(schema, path=INDEX_PATH)
    
    # 2. 获取 Writer
    # 在 0.25.1 版本中，直接按位置传入 (heap_size, num_threads)
    # 昇腾多核机器建议 num_threads 设为 12-16
    writer = index.writer(MEMORY_BUDGET, 12)

    print(f"🚀 开始索引 2000 万条英文数据 (无 ID 模式)...")
    start_time = time.time()
    count = 0

    with open(JSONL_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                
                # 3. 构造 Document 对象 (0.25.1 必须步骤)
                doc = Document()
                # 即使 JSON 里有 id，我们也只提取 contents 写入索引
                doc.add_text("contents", data.get("contents", ""))
                
                writer.add_document(doc)
                
                count += 1
                if count % BATCH_SIZE == 0:
                    elapsed = time.time() - start_time
                    print(f"已处理: {count} 条 | 速度: {int(count / elapsed)} 条/秒")
            except Exception as e:
                print(e)
                continue

    print("✨ 正在提交索引并合并段文件 (Commit)... 这需要一点时间。")
    writer.commit()
    
    # 注意：0.25.x 的合并通常在 commit 中自动处理，若想显式等待可保留此行
    # writer.wait_merging_threads() 
    
    total_time = time.time() - start_time
    print(f"✅ 索引构建完成！总耗时: {total_time/60:.2f} 分钟")

# --- 搜索函数 ---
def search_english(query_str, limit=5):
    # 搜索时打开现有索引
    index = Index.open(INDEX_PATH)
    searcher = index.searcher()
    
    # 解析查询：仅针对 contents 字段
    query = index.parse_query(query_str, ["contents"])
    hits = searcher.search(query, limit).hits
    
    print(f"\n'{query_str}' 的搜索结果 (Top {limit}):")
    for score, address in hits:
        doc = searcher.doc(address)
        # Tantivy 返回的是列表格式，取第一个元素
        content_snippet = doc["contents"][0][:200].replace("\n", " ")
        print(f"[{score:.4f}] 内容片段: {content_snippet}...")


if __name__ == "__main__":
    build_english_index()
    search_english("Horatio Hale")
    search_english("Cristoforo Rocchi")
    