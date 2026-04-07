
# _*_ coding:utf-8 _*_
# # 假设：
# nfs_script_path = /huawei/code/tune_qwen3_32b_4K_full_ptd_context_pack.sh
# 本地执行路径 local_script_path = examples/mcore/qwen3/tune_qwen3_32b_4K_full_ptd_context_pack.sh

from flask import Flask, request, jsonify
import os
import subprocess
import shutil
import threading
import shlex
import re
import logging

app = Flask(__name__)

# ---- 使用容器内的环境变量作为 TOKEN ----

WORKER_TOKEN = os.getenv("WORKER_TOKEN")  # 必须由 Docker 传入
is_running = False
running_lock = threading.Lock()
VALID_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

LOG_FILE_PATH = os.getenv("WORKER_LOG_FILE", "/tmp/slave_service/slave_service.log")
LOG_LEVEL = os.getenv("WORKER_LOG_LEVEL", "INFO").upper()
os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
logger = logging.getLogger("slave_service")
if not logger.handlers:
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False
logger.info("slave_service start, log_file=%s, log_level=%s", LOG_FILE_PATH, LOG_LEVEL)

def _sync_source_to_target(source_path: str, target_path: str):
    if not source_path or not target_path:
        return
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"source_path not found: {source_path}")
        
    if os.path.basename(source_path) != os.path.basename(target_path):
        target_path = os.path.join(target_path, os.path.basename(source_path))
    logger.info("sync start: source=%s target=%s", source_path, target_path)
    if os.path.isdir(source_path):
        os.makedirs(target_path, exist_ok=True)
        shutil.copytree(source_path, target_path, dirs_exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.copy2(source_path, target_path)
        os.chmod(target_path, 0o755)


def prepare_and_run(script_path, work_dir, optional_params):
    for k, v in optional_params.items():
        logger.info(f"param {k}={v}")

    source_path = optional_params.get("SOURCE_PATH", "")
    target_path = optional_params.get("TARGET_PATH", "")
    if source_path and target_path:
        _sync_source_to_target(source_path, target_path)

    run_script = os.path.join(work_dir, script_path)

    if not os.path.exists(run_script):
        raise FileNotFoundError(f"script not found after sync: {run_script}")

    # 构建执行命令, 先生效环境变量, 再执行拷贝后的脚本
    env_setup = (
        f"cd {shlex.quote(work_dir)}"
    )

    # 将 optional_params 全量透传为环境变量；
    # 兼容旧逻辑：若提供 HEAD_IP，则同时导出 HEAD_ADDR。
    env_assignments = []
    for key, value in optional_params.items():
        key_str = str(key).strip()
        if not key_str:
            continue
        if not VALID_ENV_KEY.match(key_str):
            continue
        env_assignments.append(f"{key_str}={shlex.quote(str(value))}")

    env_prefix = (" ".join(env_assignments) + " ") if env_assignments else ""
    cmd = f"{env_setup} && {env_prefix}bash {shlex.quote(run_script)}"
    logger.info("execute command: %s", cmd)
    # 执行
    result = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    return result, os.path.basename(run_script)


def _check_auth_token():
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return jsonify({"error": "Token required"}), 401
    token = auth_header.split("Bearer ")[1]
    if token != WORKER_TOKEN:
        return jsonify({"error": "Invalid token"}), 403
    return None


def _run_shell(command: str):
    return subprocess.run(["bash", "-lc", command], capture_output=True, text=True)


def stop_services_and_clear_npu():
    steps = [
        (
            "stop_ray",
            "ray stop --force || true",
        ),
        (
            "kill_verl",
            "pkill -f 'verl.trainer.main_ppo|verl.trainer.main_sft|main_ppo.py|ray_trainer.py' || true",
        ),
        (
            "kill_vllm",
            "pkill -f 'vllm.entrypoints.openai.api_server|vllm_api_server|vllm serve|python.*vllm'|VLLM || true",
        ),
        (
            "kill_torchrun",
            "pkill -f 'torchrun|torch.distributed.run' || true",
        ),
        (
            "clear_npu_holders",
            (
                "if command -v fuser >/dev/null 2>&1; then "
                "for dev in /dev/davinci* /dev/hisi_hdc /dev/devmm_svm; do "
                "[ -e \"$dev\" ] && fuser -k \"$dev\" >/dev/null 2>&1 || true; "
                "done; "
                "fi"
            ),
        ),
        (
            "npu_status",
            "if command -v npu-smi >/dev/null 2>&1; then npu-smi info || true; else echo 'npu-smi not found'; fi",
        ),
    ]

    results = []
    for name, cmd in steps:
        logger.info(f"clean up cmd:    {cmd}")
        r = _run_shell(cmd)
        results.append(
            {
                "step": name,
                "returncode": r.returncode,
                "stdout": r.stdout,
                "stderr": r.stderr,
            }
        )
    return results


@app.route("/cleanup", methods=["POST"])
def cleanup_worker():
    auth_err = _check_auth_token()
    if auth_err is not None:
        return auth_err
    logger.info("clean up executing!")
    cleanup_results = stop_services_and_clear_npu()
    return jsonify(
        {
            "message": "Cleanup completed: ray/verl/vllm stopped and NPU cleanup commands executed.",
            "results": cleanup_results,
        }
    )


@app.route("/run", methods=["POST"])
def run_script():
    global is_running

    # ------------------ Check TOKEN ------------------
    auth_err = _check_auth_token()
    if auth_err is not None:
        return auth_err

    # ------------------ Check Status ------------------
    if not running_lock.acquire(blocking=False):
        return jsonify({"error": "Task is already running on this worker"}), 423  # HTTP locked

    is_running = True
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"error": "request body must be a JSON object"}), 400
        params = data.get("params", [])
        optional_params = data.get("optional_params", {})
        if not isinstance(params, list) or len(params) < 2:
            return jsonify(
                {
                    "error": "params must be a list: [script_path, work_dir], optional args via optional_params dict"
                }
            ), 400
        if optional_params is None:
            optional_params = {}
        if not isinstance(optional_params, dict):
            return jsonify({"error": "optional_params must be a dict"}), 400

        if data.get("cleanup_before_run", False):
            stop_services_and_clear_npu()

        script_path, work_dir = params[:2]

        result, local_script_path = prepare_and_run(
            script_path=script_path,
            work_dir=work_dir,
            optional_params=optional_params,
        )

        return jsonify({
            "script_local_copy": local_script_path,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        })

    finally:
        is_running = False
        running_lock.release()


@app.route("/run-cmd", methods=["POST"])
def run_command():
    # ------------------ Check TOKEN ------------------
    auth_header = request.headers.get("Authorization", "")
    if not auth_header or not auth_header.startswith("Bearer "):
        return jsonify({"error": "Token required"}), 401

    token = auth_header.split("Bearer ")[1]

    if token != WORKER_TOKEN:
        return jsonify({"error": "Invalid token"}), 403

    data = request.json or {}
    command = data.get("command")
    if not command:
        return jsonify({"error": "Command is required in request body (e.g., {'command': 'npu-smi info'})"}), 400

    try:
        # 执行客户端传来的命令，支持通过 shell=True 执行复杂字符串指令
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        return jsonify({
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=6531, threaded=True)