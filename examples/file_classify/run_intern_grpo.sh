#!/usr/bin/env bash

set -x
ulimit -n 65535
# export VLLM_ATTENTION_BACKEND=XFORMERS
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

PROJECT_NAME=${PROJECT_NAME:-"JR0197-GRPO-intern"}
EXP_NAME=${EXP_NAME:-"dense"}

RAY_DATA_HOME=${RAY_DATA_HOME:-"/trainer_env/ruoyu/data/file_classify_sample_v2"}
MODEL_PATH=${MODEL_PATH:-"/trainer_env/huawei/fuge/mcore2hf_model/Fenji_internlm3-8b-instructs_v8/20000"}
TRAIN_FILE=${TRAIN_FILE:-"${RAY_DATA_HOME}/train.parquet"}
VAL_FILE=${VAL_FILE:-"${RAY_DATA_HOME}/val.parquet"}
LOG_DIR="/trainer_env/ruoyu/log/${PROJECT_NAME}/${EXP_NAME}"
mkdir -p $LOG_DIR
export TENSORBOARD_DIR="$LOG_DIR/tensorboard"
CKPTS_DIR=${CKPTS_DIR:-"${LOG_DIR}/ckpts"}

N_GPUS=${N_GPUS:-8}
N_NODES=${N_NODES:-1}
TP_SIZE=${TP_SIZE:-4}
ROLLOUT_N=${ROLLOUT_N:-8}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}

PROJECT_DIR="$(pwd)"
REWARD_FILE="$PROJECT_DIR/examples/union_pay/file_classify/rule_reward_file_classify.py"
REWARD_FN_NAME=${REWARD_FN_NAME:-"compute_score"}

export TENSORBOARD_DIR="$LOG_DIR/tensorboard"
mkdir -p $LOG_DIR

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=256 \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    critic.model.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16 \
    critic.model.fsdp_config.dtype=bfloat16 \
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
    trainer.test_freq=100 \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    data.trust_remote_code=True \
    actor_rollout_ref.model.trust_remote_code=True \
    "$@" | tee "$LOG_DIR/run.log"