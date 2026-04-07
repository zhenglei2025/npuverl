import argparse
import json

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Test vLLM OpenAI-compatible chat endpoint.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--prompt", default="你好，请简要介绍你自己。")
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }

    resp = requests.post(url, headers={"Content-Type": "application/json"}, data=json.dumps(payload), timeout=300)
    resp.raise_for_status()
    result = resp.json()

    print("=== Raw Response ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n=== Assistant Output ===")
    print(result["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()