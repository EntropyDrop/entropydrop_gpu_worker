#!/usr/bin/env bash
set -euo pipefail

# SKING_DDJ_v131 production: one task-group stage-1 coordinator worker and one resident UV worker.
# Network infrastructure is owned by ~/start_sking_network.sh.
SKING_SERVICE_NAME="sking-v61-render-to-uv"
DENSE_UV_INSTANCES=1
DENSE_UV_SERVICE_NAMES=("$SKING_SERVICE_NAME")
for ((worker_index = 2; worker_index <= DENSE_UV_INSTANCES; worker_index++)); do
  DENSE_UV_SERVICE_NAMES+=("$SKING_SERVICE_NAME-$worker_index")
done
REAL_TO_RENDER_SERVICE_NAME="real-to-render2"
REAL_TO_RENDER_INSTANCES=1
REAL_TO_RENDER_SERVICE_NAMES=("$REAL_TO_RENDER_SERVICE_NAME")
for ((worker_index = 2; worker_index <= REAL_TO_RENDER_INSTANCES; worker_index++)); do
  REAL_TO_RENDER_SERVICE_NAMES+=("$REAL_TO_RENDER_SERVICE_NAME-$worker_index")
done
IMAGE_TO_SKIN_SERVICE_NAME="image-to-skin2"
CONDA_ENV="/home/ds/miniconda3/envs/sking-v61-worker"
IMAGE_TO_SKIN_CONDA_ENV="/home/ds/miniconda3/envs/sking-image-to-skin-worker"
WORKER_ROOT="/home/ds/llms/github/entropydrop_gpu_worker"
REAL_TO_RENDER_ROOT="/home/ds/llms/github/entropydrop_real_to_render_worker"
TOOLKIT_ROOT="/home/ds/llms/SkingToolkit"
SKING_ROOT="/home/ds/llms/Sking"
DMR_ROOT="/home/ds/llms/github/differentiable_minecraft_renderer"
CHECKPOINT="$WORKER_ROOT/releases/SKING_DDJ_v131/parser.pt"
MAPPINGS="$WORKER_ROOT/releases/SKING_DDJ_v131/mappings"
PYTHON="$CONDA_ENV/bin/python"
IMAGE_TO_SKIN_PYTHON="$IMAGE_TO_SKIN_CONDA_ENV/bin/python"
REAL_TO_RENDER_PYTHON="$REAL_TO_RENDER_ROOT/.venv/bin/python"
PM2="$CONDA_ENV/bin/pm2"
ACTION="${1:-deploy}"
REDIS_TUNNEL_PORT="6380"
HTTP_PROXY_PORT="9100"

export PATH="$CONDA_ENV/bin:$PATH"
export ENV_FILE="$WORKER_ROOT/.env"
export SKING_TOOLKIT_ROOT="$TOOLKIT_ROOT"
export SKING_ROOT_DIR="$SKING_ROOT"
export DMR_ROOT_DIR="$DMR_ROOT"
export DENSE_UV_DEVICE="cuda"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GPU_WORKER_QUEUE="queue_render_to_uv"
export PYTHONUNBUFFERED="1"
export HF_HOME="/home/ds/.cache/huggingface"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_dir() {
  if [[ ! -d "$1" ]]; then
    echo "Missing required directory: $1" >&2
    exit 1
  fi
}

preflight() {
  require_dir "$WORKER_ROOT"
  require_dir "$MAPPINGS"
  require_file "$CHECKPOINT"
  require_file "$WORKER_ROOT/run_worker.py"
  require_file "$WORKER_ROOT/dense_uv_runtime.py"
  require_file "$WORKER_ROOT/dense_uv_resident.py"
  require_file "$WORKER_ROOT/releases/SKING_DDJ_v131/release.json"
  require_dir "$REAL_TO_RENDER_ROOT"
  require_file "$REAL_TO_RENDER_ROOT/run_worker.py"
  require_file "$REAL_TO_RENDER_ROOT/task_group.py"
  require_file "$REAL_TO_RENDER_PYTHON"
  require_file "$PYTHON"
  require_file "$PM2"

  "$PYTHON" -c \
    "import boto3, dotenv, redis, rq, torch, torchvision, transformers; print('Python runtime OK:', torch.__version__, transformers.__version__)"
  "$PYTHON" -m py_compile \
    "$WORKER_ROOT/dense_uv_runtime.py" \
    "$WORKER_ROOT/dense_uv_resident.py" \
    "$WORKER_ROOT/dense_uv_cache.py" \
    "$WORKER_ROOT/bundled_dense_uv_runtime.py" \
    "$WORKER_ROOT/intermediate_cache.py" \
    "$WORKER_ROOT/s3_utils.py" \
    "$WORKER_ROOT/worker_tasks.py" \
    "$WORKER_ROOT/run_worker.py"
  "$REAL_TO_RENDER_PYTHON" -m py_compile \
    "$REAL_TO_RENDER_ROOT/config.py" \
    "$REAL_TO_RENDER_ROOT/intermediate_cache.py" \
    "$REAL_TO_RENDER_ROOT/storage.py" \
    "$REAL_TO_RENDER_ROOT/task_group.py" \
    "$REAL_TO_RENDER_ROOT/recovery.py" \
    "$REAL_TO_RENDER_ROOT/tasks.py" \
    "$REAL_TO_RENDER_ROOT/run_worker.py"

}

wait_for_network() {
  if ! "$PYTHON" -c '
import socket
import sys
import time

ports = [int(value) for value in sys.argv[1:]]
deadline = time.monotonic() + 30
pending = set(ports)
while pending and time.monotonic() < deadline:
    for port in tuple(pending):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pending.remove(port)
        except OSError:
            pass
    if pending:
        time.sleep(0.5)
if pending:
    raise SystemExit("Network infrastructure is not ready on ports: " + ", ".join(map(str, sorted(pending))))
' "$REDIS_TUNNEL_PORT" "$HTTP_PROXY_PORT"; then
    echo "Start it first with: /home/ds/start_sking_network.sh deploy" >&2
    exit 1
  fi
}

delete_if_present() {
  local service_name="$1"
  if "$PM2" describe "$service_name" >/dev/null 2>&1; then
    "$PM2" delete "$service_name"
  fi
}

start_real_to_render() {
  local service_name="$1"
  # Do not leak the Dense UV worker's environment overrides into this worker;
  # its own configuration continues to load from its repository/cwd.
  (
    unset ENV_FILE SKING_TOOLKIT_ROOT SKING_ROOT_DIR DMR_ROOT_DIR
    unset DENSE_UV_DEVICE GPU_WORKER_QUEUE HF_HUB_OFFLINE
    unset TRANSFORMERS_OFFLINE
    cd "$REAL_TO_RENDER_ROOT"
    "$PM2" start ./run_worker.py \
      --name "$service_name" \
      --cwd "$REAL_TO_RENDER_ROOT" \
      --interpreter "$REAL_TO_RENDER_PYTHON" \
      --time --restart-delay 5000 --kill-timeout 660000 \
      -- queue_real_to_render
  )
}

start_missing_real_to_render_instances() {
  local service_name
  for service_name in "${REAL_TO_RENDER_SERVICE_NAMES[@]}"; do
    # Preserve existing instances and their in-flight jobs during expansion.
    if ! "$PM2" describe "$service_name" >/dev/null 2>&1; then
      start_real_to_render "$service_name"
    fi
  done
}


start_dense_uv() {
  local service_name="$1"
  local action="${2:-start}"
  (
    export DENSE_UV_ALLOWED_MODEL_VERSIONS="SKING_DDJ_v131"
    export SKING_DDJ_V131_PYTHON="/home/ds/miniconda3/envs/qwen-image-train/bin/python"
    export DENSE_UV_EXECUTION_MODE="${DENSE_UV_EXECUTION_MODE:-resident}"
    export DENSE_UV_PRELOAD_MODEL_VERSION="SKING_DDJ_v131"
    export DENSE_UV_PRELOAD_CHECKPOINT_FILE="SKING_DDJ_v131/parser.pt"
    export DENSE_UV_PRELOAD_MAPPINGS_DIR="SKING_DDJ_v131/mappings"
    if [[ "$action" == restart ]] && "$PM2" describe "$service_name" >/dev/null 2>&1; then
      # PM2 applies kill_timeout before signaling RQ, allowing an in-flight
      # job to finish its warm shutdown before loading the new code/models.
      "$PM2" restart "$service_name" --update-env --restart-delay 5000 --kill-timeout 620000
    else
      "$PM2" start "$PYTHON" \
        --name "$service_name" \
        --cwd "$WORKER_ROOT" \
        --interpreter none \
        --time --restart-delay 5000 --kill-timeout 620000 \
        -- "$WORKER_ROOT/run_worker.py" queue_render_to_uv
    fi
  )
}

start_missing_dense_uv_instances() {
  local service_name
  for service_name in "${DENSE_UV_SERVICE_NAMES[@]}"; do
    if ! "$PM2" describe "$service_name" >/dev/null 2>&1; then
      start_dense_uv "$service_name"
    fi
  done
}

case "$ACTION" in
  deploy|restart)
    preflight
    wait_for_network
    for service_name in "${DENSE_UV_SERVICE_NAMES[@]}"; do
      delete_if_present "$service_name"
    done
    for service_name in "${REAL_TO_RENDER_SERVICE_NAMES[@]}"; do
      delete_if_present "$service_name"
    done
    delete_if_present "$IMAGE_TO_SKIN_SERVICE_NAME"
    start_missing_dense_uv_instances
    start_missing_real_to_render_instances
    "$PM2" save
    "$PM2" status "${DENSE_UV_SERVICE_NAMES[@]}" "${REAL_TO_RENDER_SERVICE_NAMES[@]}"
    ;;
  add-dense|restart-dense)
    require_file "$PYTHON"
    require_file "$WORKER_ROOT/dense_uv_resident.py"
    require_file "$WORKER_ROOT/releases/SKING_DDJ_v131/release.json"
    wait_for_network
    if [[ "$ACTION" == restart-dense ]]; then
      for service_name in "${DENSE_UV_SERVICE_NAMES[@]}"; do
        start_dense_uv "$service_name" restart
      done
    else
      start_missing_dense_uv_instances
    fi
    "$PM2" save
    "$PM2" status "${DENSE_UV_SERVICE_NAMES[@]}"
    ;;
  add-real)
    require_file "$REAL_TO_RENDER_PYTHON"
    require_file "$REAL_TO_RENDER_ROOT/run_worker.py"
    require_file "$PM2"
    wait_for_network
    start_missing_real_to_render_instances
    "$PM2" save
    "$PM2" status "${REAL_TO_RENDER_SERVICE_NAMES[@]}"
    ;;
  stop)
    "$PM2" stop "${DENSE_UV_SERVICE_NAMES[@]}" "${REAL_TO_RENDER_SERVICE_NAMES[@]}"
    "$PM2" save
    ;;
  delete)
    for service_name in "${DENSE_UV_SERVICE_NAMES[@]}"; do
      delete_if_present "$service_name"
    done
    for service_name in "${REAL_TO_RENDER_SERVICE_NAMES[@]}"; do
      delete_if_present "$service_name"
    done
    delete_if_present "$IMAGE_TO_SKIN_SERVICE_NAME"
    "$PM2" save
    ;;
  status)
    "$PM2" status "${DENSE_UV_SERVICE_NAMES[@]}" "${REAL_TO_RENDER_SERVICE_NAMES[@]}"
    ;;
  logs)
    case "${2:-all}" in
      sking)
        log_files=()
        for service_name in "${DENSE_UV_SERVICE_NAMES[@]}"; do
          log_files+=("${PM2_HOME:-/home/ds/.pm2}/logs/$service_name-out.log"
                      "${PM2_HOME:-/home/ds/.pm2}/logs/$service_name-error.log")
        done
        exec tail -n 100 -F "${log_files[@]}"
        ;;
      real-to-render|real)
        log_files=()
        for service_name in "${REAL_TO_RENDER_SERVICE_NAMES[@]}"; do
          log_files+=("${PM2_HOME:-/home/ds/.pm2}/logs/$service_name-out.log"
                      "${PM2_HOME:-/home/ds/.pm2}/logs/$service_name-error.log")
        done
        exec tail -n 100 -F "${log_files[@]}"
        ;;
      image-to-skin|image) exec "$PM2" logs "$IMAGE_TO_SKIN_SERVICE_NAME" --lines 100 ;;
      all) exec "$PM2" logs --lines 100 ;;
      *) echo "Unknown log target: ${2}" >&2; exit 2 ;;
    esac
    ;;
  *)
    echo "Usage: $0 [deploy|restart|restart-dense|add-dense|add-real|stop|delete|status|logs [all|sking|real|image]]" >&2
    exit 2
    ;;
esac
