#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash scripts/g00_baseline.sh {g03|g04-short|g04-extended} {config|run}" >&2
    exit 2
fi
stage=$1
action=$2
case "$stage" in
    g03) steps=1; wall=25m ;;
    g04-short) steps=${G04_SHORT_STEPS:-5}; wall=35m ;;
    g04-extended) steps=${G04_EXTENDED_STEPS:-20}; wall=90m ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
case "$action" in
    config|run) ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
if ! [[ "$steps" =~ ^[1-9][0-9]?$ ]] ||
    [[ "$stage" == g04-short && ( "$steps" -lt 5 || "$steps" -gt 10 ) ]] ||
    [[ "$stage" == g04-extended && ( "$steps" -lt 20 || "$steps" -gt 50 ) ]]; then
    echo "Requested optimizer steps are outside the stage budget" >&2
    exit 2
fi

: "${MODEL_PATH:?Set MODEL_PATH to the local Qwen2.5-3B-Instruct snapshot}"
: "${TRAIN_PARQUET:?Set TRAIN_PARQUET}"
: "${VAL_PARQUET:?Set VAL_PARQUET}"
: "${RUN_ROOT:?Set RUN_ROOT to a persistent data directory}"
: "${RETRIEVER_URL:=http://127.0.0.1:8000/retrieve}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_ATTENTION_BACKEND=XFORMERS
run_dir="$RUN_ROOT/$stage"
args=(
    algorithm.mode=baseline algorithm.adv_estimator=grpo reward_model.enable=false
    "data.train_files=$TRAIN_PARQUET" "data.val_files=$VAL_PARQUET"
    data.train_batch_size=2 data.val_batch_size=2 data.seed=42
    data.max_start_length=384 data.max_prompt_length=1024
    data.max_response_length=128 data.max_obs_length=192 max_turns=2
    "actor_rollout_ref.model.path=$MODEL_PATH"
    actor_rollout_ref.model.enable_gradient_checkpointing=true
    actor_rollout_ref.model.use_remove_padding=false
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
    actor_rollout_ref.actor.state_masking=true actor_rollout_ref.actor.use_kl_loss=true
    actor_rollout_ref.actor.entropy_coeff=0.0
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.use_dynamic_bsz=false
    actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_micro_batch_size=1
    actor_rollout_ref.actor.fsdp_config.param_offload=false
    actor_rollout_ref.actor.fsdp_config.grad_offload=false
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.load_format=dummy_hf
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.n_agent=2 actor_rollout_ref.rollout.engine_seed=0
    actor_rollout_ref.rollout.enforce_eager=true actor_rollout_ref.rollout.free_cache_engine=true
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30
    actor_rollout_ref.rollout.log_prob_micro_batch_size=1
    actor_rollout_ref.ref.log_prob_micro_batch_size=1 actor_rollout_ref.ref.fsdp_config.param_offload=true
    trainer.n_gpus_per_node=1 trainer.nnodes=1
    "trainer.total_epochs=$steps" "trainer.total_training_steps=$steps" "trainer.save_freq=$steps"
    '+trainer.val_before_train=false' trainer.val_after_train=false trainer.test_freq=-1
    'trainer.logger=[console]' trainer.default_hdfs_dir=null "trainer.experiment_name=$stage"
    "trainer.default_local_dir=$run_dir/checkpoints" "hydra.run.dir=$run_dir/hydra"
    "retriever.url=$RETRIEVER_URL" retriever.topk=3
)
if [[ "$action" == config ]]; then
    exec python -B -m verl.trainer.main_ppo --cfg job --resolve "${args[@]}"
fi

[[ -r "$TRAIN_PARQUET" && -r "$VAL_PARQUET" && -r "$MODEL_PATH/config.json" && -r "$MODEL_PATH/model.safetensors.index.json" ]]
curl -fsS --max-time 15 -H 'Content-Type: application/json' \
    --data '{"queries":["Wikipedia"],"topk":1,"return_scores":true}' "$RETRIEVER_URL" > /dev/null
mkdir -p "$RUN_ROOT"
mkdir "$run_dir"
git rev-parse HEAD > "$run_dir/git-head.txt"
git status --short > "$run_dir/git-status.txt"
python -B -m verl.trainer.main_ppo --cfg job --resolve "${args[@]}" > "$run_dir/config.yaml"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
    --format=csv,nounits -l 1 > "$run_dir/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
timeout --signal=INT --kill-after=45s "$wall" \
    python -B -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$run_dir/train.log"
