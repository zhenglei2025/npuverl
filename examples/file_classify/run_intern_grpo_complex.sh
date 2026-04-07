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
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_CONTENTS=${SAVE_CONTENTS:-"['model', 'optimizer', 'extra', 'hf_model']"}
BASE_LR=${BASE_LR:-1e-6}
LR_WARMUP_RATIO=${LR_WARMUP_RATIO:-0.05}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.1}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-128}
USE_KL_LOSS=${USE_KL_LOSS:-True}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
KL_LOSS_TYPE=${KL_LOSS_TYPE:-low_var_kl}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1.0}
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
ROLLOUT_TOP_K=${ROLLOUT_TOP_K:--1}
STAGE1_TEMPERATURE=${STAGE1_TEMPERATURE:-1.0}
STAGE1_TOP_P=${STAGE1_TOP_P:-1.0}
STAGE2_TEMPERATURE=${STAGE2_TEMPERATURE:-0.7}
STAGE2_TOP_P=${STAGE2_TOP_P:-0.9}
ENABLE_TWO_STAGE_ANNEAL_BY_STEPS=${ENABLE_TWO_STAGE_ANNEAL_BY_STEPS:-false}
STAGE1_STEPS=${STAGE1_STEPS:-1000}
STAGE2_STEPS=${STAGE2_STEPS:-1000}
ENABLE_ONLINE_HARDCASE_REPLAY=${ENABLE_ONLINE_HARDCASE_REPLAY:-false}
ONLINE_HARD_RATIO=${ONLINE_HARD_RATIO:-0.3}
ONLINE_HARD_EMA_DECAY=${ONLINE_HARD_EMA_DECAY:-0.9}
ONLINE_HARD_SCORE_THRESHOLD=${ONLINE_HARD_SCORE_THRESHOLD:-1.0}
ONLINE_HARD_SCORE_SCALE=${ONLINE_HARD_SCORE_SCALE:-1.0}
ONLINE_HARD_TEMPERATURE=${ONLINE_HARD_TEMPERATURE:-1.0}
ONLINE_HARD_MIN_WEIGHT=${ONLINE_HARD_MIN_WEIGHT:-0.05}
ONLINE_HARD_REPLACEMENT=${ONLINE_HARD_REPLACEMENT:-true}
export JR0197_S_REWARD_MODE="dense"

PROJECT_DIR="$(pwd)"
REWARD_FILE="$PROJECT_DIR/examples/union_pay/file_classify/rule_reward_file_classify.py"
REWARD_FN_NAME=${REWARD_FN_NAME:-"compute_score"}
SAMPLER_FILE="$PROJECT_DIR/examples/union_pay/file_classify/hardcase_curriculum_sampler.py"



run_grpo() {
    local run_exp_name="$1"
    local run_ckpt_dir="$2"
    local run_epochs="$3"
    local run_temperature="$4"
    local run_top_p="$5"
    local run_total_steps="$6"
    shift 6
    local sampler_args=()
    if [[ "${ENABLE_ONLINE_HARDCASE_REPLAY}" == "true" ]]; then
        sampler_args+=(
            data.dataloader_num_workers=0
            data.sampler.class_name=HardCaseReplayCurriculumSampler
            "data.sampler.class_path=file://${SAMPLER_FILE}"
            "data.sampler.hard_ratio=${ONLINE_HARD_RATIO}"
            "data.sampler.ema_decay=${ONLINE_HARD_EMA_DECAY}"
            "data.sampler.hard_score_threshold=${ONLINE_HARD_SCORE_THRESHOLD}"
            "data.sampler.score_scale=${ONLINE_HARD_SCORE_SCALE}"
            "data.sampler.temperature=${ONLINE_HARD_TEMPERATURE}"
            "data.sampler.min_weight=${ONLINE_HARD_MIN_WEIGHT}"
            "data.sampler.replacement=${ONLINE_HARD_REPLACEMENT}"
        )
    fi
    local trainer_steps_args=()
    if [[ "${run_total_steps}" -gt 0 ]]; then
        trainer_steps_args+=("trainer.total_training_steps=${run_total_steps}")
    fi
    
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        data.train_files="${TRAIN_FILE}" \
        data.val_files="${VAL_FILE}" \
        data.train_batch_size=256 \
        data.max_prompt_length=1024 \
        data.max_response_length="${MAX_RESPONSE_LEN}" \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        actor_rollout_ref.model.path="${MODEL_PATH}" \
        actor_rollout_ref.actor.optim.lr="${BASE_LR}" \
        actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio="${LR_WARMUP_RATIO}" \
        actor_rollout_ref.actor.optim.min_lr_ratio="${MIN_LR_RATIO}" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
        actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}" \
        actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
        actor_rollout_ref.actor.kl_loss_type="${KL_LOSS_TYPE}" \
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
        actor_rollout_ref.rollout.temperature="${run_temperature}" \
        actor_rollout_ref.rollout.top_p="${run_top_p}" \
        actor_rollout_ref.rollout.top_k="${ROLLOUT_TOP_K}" \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.checkpoint.save_contents="${SAVE_CONTENTS}" \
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
        trainer.experiment_name="${run_exp_name}" \
        trainer.default_local_dir="${run_ckpt_dir}" \
        trainer.n_gpus_per_node="${N_GPUS}" \
        trainer.nnodes=${N_NODES} \
        trainer.val_before_train=False \
        trainer.resume_mode=auto \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.ref.fsdp_config.forward_prefetch=True \
        ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
        ++actor_rollout_ref.ref.entropy_from_logits_with_chunking=True \
        trainer.save_freq=100 \
        trainer.test_freq=-1 \
        trainer.total_epochs="${run_epochs}" \
        data.trust_remote_code=True \
        actor_rollout_ref.model.trust_remote_code=True \
        trainer.rollout_data_dir="$LOG_DIR/rollout" \
        "${trainer_steps_args[@]}" \
        "${sampler_args[@]}" \
        "$@"
}

if [[ "${ENABLE_TWO_STAGE_ANNEAL_BY_STEPS}" == "true" ]]; then
    # Stage-2 resumes from stage-1 in the same checkpoint directory.
    STAGE2_TOTAL_STEPS=$((STAGE1_STEPS + STAGE2_STEPS))
    run_grpo "${EXP_NAME}" "${CKPTS_DIR}" "${TOTAL_EPOCHS}" "${STAGE1_TEMPERATURE}" "${STAGE1_TOP_P}" "${STAGE1_STEPS}" "$@" | tee run_stage1.log
    run_grpo "${EXP_NAME}" "${CKPTS_DIR}" "${TOTAL_EPOCHS}" "${STAGE2_TEMPERATURE}" "${STAGE2_TOP_P}" "${STAGE2_TOTAL_STEPS}" "$@" | tee run_stage2.log
else
    run_grpo "${EXP_NAME}" "${CKPTS_DIR}" "${TOTAL_EPOCHS}" "${ROLLOUT_TEMPERATURE}" "${ROLLOUT_TOP_P}" 0 "$@" | tee run.log
fi

