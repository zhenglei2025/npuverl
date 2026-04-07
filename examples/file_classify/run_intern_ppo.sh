#!/usr/bin/env bash

set -x
ulimit -n 65535
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

PROJECT_NAME=${PROJECT_NAME:-"JR0197-PPO-Qwen"}
EXP_NAME=${EXP_NAME:-"Qwen-8b-jr0197-ppo"}

LOG_DIR=${LOG_DIR:-"/trainer_env/ruoyu/log/file_classify_ppo"}
RAY_DATA_HOME=${RAY_DATA_HOME:-"/trainer_env/ruoyu/data/file_classify_sample_v2"}
MODEL_PATH=${MODEL_PATH:-"/trainer_env/huawei/model/Qwen3-8B"}
TRAIN_FILE=${TRAIN_FILE:-"${RAY_DATA_HOME}/train.parquet"}
VAL_FILE=${VAL_FILE:-"${RAY_DATA_HOME}/val.parquet"}
CKPTS_DIR=${CKPTS_DIR:-"${LOG_DIR}/ckpts/${PROJECT_NAME}/${EXP_NAME}"}

N_GPUS=${N_GPUS:-8}
N_NODES=${N_NODES:-1}
TP_SIZE=${TP_SIZE:-4}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}

PROJECT_DIR="$(pwd)"
REWARD_FILE=${REWARD_FILE:-"$PROJECT_DIR/examples/union_pay/file_classify/rule_reward_file_classify.py"}
REWARD_FN_NAME=${REWARD_FN_NAME:-"compute_score"}

export TENSORBOARD_DIR="$LOG_DIR/tensorboard"
export LOG_FILE="$LOG_DIR/run_ppo.log"
mkdir -p "$LOG_DIR"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    critic.model.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16 \
    critic.model.fsdp_config.dtype=bfloat16 \
    critic.optim.lr=5e-6 \
    critic.model.path="${MODEL_PATH}" \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=1 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=False \
    custom_reward_function.path="${REWARD_FILE}" \
    custom_reward_function.name="${REWARD_FN_NAME}" \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console", "tensorboard"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=${N_NODES} \
    trainer.val_before_train=False \
    trainer.resume_mode=auto \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True \
    ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    ++actor_rollout_ref.ref.entropy_from_logits_with_chunking=True \
    trainer.save_freq=100 \
    trainer.test_freq=300 \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    data.trust_remote_code=True \
    actor_rollout_ref.model.trust_remote_code=True \
    "$@" | tee ${LOG_DIR}