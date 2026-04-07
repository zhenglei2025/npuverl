import argparse
import json
import os
import uvicorn
from typing import Optional, List
from fastapi import FastAPI
from pydantic import BaseModel
from tantivy import Index, SchemaBuilder

# 1. 简化的配置类
class Config:
    def __init__(
        self,
        index_path: str = "./tantivy_index",
        retrieval_topk: int = 10,
    ):
        self.index_path = index_path
        self.retrieval_topk = retrieval_topk

# 2. Tantivy 实现的 BM25 检索器
class BM25Retriever:
    def __init__(self, config):
        self.index_path = config.index_path
        self.topk = config.retrieval_topk
        
        # 加载已有的索引
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"Tantivy index not found at {self.index_path}")
        
        self.index = Index.open(self.index_path)
        
    def _search(self, query_str: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
            
        searcher = self.index.searcher()
        
        try:
            query = self.index.parse_query(query_str, ["contents"])
            hits = searcher.search(query, num).hits
        except Exception as e:
            print(f"Search error: {e}")
            return ([], []) if return_score else []

        results = []
        scores = []
        
        for score, address in hits:
            doc = searcher.doc(address)
            # 兼容处理：Tantivy 返回通常是列表
            content = doc["contents"][0] if isinstance(doc["contents"], list) else doc["contents"]
            
            # 因为没有了 id 字段，我们只返回内容相关的信息
            results.append({
                "title": content.split("\n")[0].strip('"'),
                "text": "\n".join(content.split("\n")[1:]),
                "contents": content,
            })
            scores.append(float(score))

        if return_score:
            return results, scores
        else:
            return results

    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        results = []
        scores = []
        for query in query_list:
            if return_score:
                item_result, item_score = self._search(query, num, True)
                results.append(item_result)
                scores.append(item_score)
            else:
                item_result = self._search(query, num, False)
                results.append(item_result)
        
        return (results, scores) if return_score else results

# --- FastAPI 部分 ---

app = FastAPI()

class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False

@app.post("/retrieve")
def retrieve_endpoint(request: QueryRequest):
    topk = request.topk if request.topk else config.retrieval_topk

    # 执行检索
    search_res = retriever.batch_search(
        query_list=request.queries, num=topk, return_score=request.return_scores
    )

    if request.return_scores:
        results, scores = search_res
        resp = []
        for i in range(len(results)):
            combined = [
                {"document": doc, "score": score} 
                for doc, score in zip(results[i], scores[i])
            ]
            resp.append(combined)
    else:
        resp = search_res
    print(resp)
    return {"result": resp}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Tantivy BM25 retriever.")
    parser.add_argument("--index_path", type=str, default="/trainer_env/ruoyu/data/search_engine/wiki-18-test-index", help="Path to Tantivy index directory.")
    parser.add_argument("--topk", type=int, default=5, help="Default topk.")
    parser.add_argument("--port", type=int, default=8086)

    args = parser.parse_args()

    # 初始化全局配置和检索器
    config = Config(
        index_path=args.index_path,
        retrieval_topk=args.topk
    )
    
    retriever = BM25Retriever(config)

    print(f"✅ Tantivy Retriever Server started on port {args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)