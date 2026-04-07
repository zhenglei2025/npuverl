import torch



def is_torch_npu_available(check_device=True) -> bool:
    if not hasattr(torch, "npu"):
        print("no torch npu")
        return False
    
    if torch.npu.is_available():
        print("npu avaliable")
        return True
    else:
        print("npu not avaliable")
        return False


def is_torch_npu_available2() -> bool:
    """Check the availability of NPU"""
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except ImportError:
        return False

is_torch_npu_available()

print(f"avaliable 2 {is_torch_npu_available2()}")


from vllm import LLM

# 初始化模型（这里会打印大量日志，注意查看）
llm = LLM(model="/trainer_env/ruoyu/model/Qwen2.5-0.5B-Instruct", trust_remote_code=True)

# 方法 2.1: 查看引擎配置属性
# 注意：不同版本的 vLLM 属性位置可能略有不同
# 通常在 llm.llm_engine.model_executor.driver_worker.model_runner 中
# 但最简单的是直接看 engine_config
print(f"Current Attention Backend: {llm.llm_engine.model_config.attention_backend}")

# 方法 2.2: 检查全局设置（如果设置了环境变量）
import os
env_backend = os.getenv("VLLM_ATTENTION_BACKEND")
print(f"Environment Variable Backend: {env_backend}")
