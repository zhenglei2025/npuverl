
# 日志路径需要修改, 添加 TaskID
LOG_DIR="/trainer_env/ruoyu/log/vllm_debug"

if [ ! -d "$LOG_DIR" ]; then
    mkdir $LOG_DIR
    chmod 775 $LOG_DIR
    echo "目录 $LOG_DIR 已创建并设置权限。"
else
    echo "目录 $LOG_DIR 已存在，跳过创建。"
fi

TIMESTAMP=$(date +"%Y%m%d_%H")
export HEAD_ADDR=$HEAD_ADDR
export NNODES=$NNODES
export IP_END=$IP_END
export SOURCE_PATH=$SOURCE_PATH
export TARGET_PATH=$TARGET_PATH
export MODEL_PATH=$MODEL_PATH
export TP_SIZE=$TP_SIZE
export PP_SIZE=$PP_SIZE

# 这里是实际执行的 SFT 训练的路径, 需要修改为自己的路径
nohup bash ./examples/union_pay/vllm_server/vllm_start_multi.sh> "${LOG_DIR}/vllm_rank${HEAD_ADDR}_${IP_END}_${TIMESTAMP}.log" 2>&1 &