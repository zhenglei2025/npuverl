
# 日志路径需要修改, 添加 TaskID
# eg:
# sh ./examples/union_pay/single.sh /home/up_docker/verl examples/union_pay/detach_run_rl.sh 
# SOURCE_PATH=/trainer_env/ruoyu/ry_workspace/verl_npu/examples/union_pay 
# TARGET_PATH=/home/up_docker/verl/examples 
# DEFAULT_SH=examples/union_pay/file_classify/run_intern_ppo.sh

LOG_DIR="/trainer_env/ruoyu/log/slaver_debug"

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
export DEFAULT_SH=$DEFAULT_SH

# 这里是实际执行的 SFT 训练的路径, 需要修改为自己的路径
nohup bash ./examples/union_pay/multi_node_train.sh > "${LOG_DIR}/training_rank${HEAD_ADDR}_${IP_END}_${TIMESTAMP}.log" 2>&1 &