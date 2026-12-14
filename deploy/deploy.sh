#!/usr/bin/env bash
# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic_deploy/deploy.sh
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

# Standalone sparse policy launcher. Build once with scripts/build_cpp.sh production.
set -euo pipefail
deploy_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
release_root="$(cd "$deploy_root/.." && pwd)"
mode="${1:-}"
usage() {
  cat <<EOF
Usage: $0 {sim|sim-rt} [options...] | real NETWORK_INTERFACE [options...]
  --validate-only              Complete offline acceptance and binding; never start the controller
  --checkpoint PATH             Model prefix or portable bundle directory (default: policy/anchor_1_release_v0)
  --obs-config PATH             Observation YAML (default: beside selected model)
  --obs-architecture auto|legacy|feedback  Check YAML architecture (default: auto)
  --error-source reference|reconstructed  Feedback source (default: YAML)
  --feedback-decoder-recipe RECIPE  Diagnostic decoder (default: model identity profile, otherwise V5)
  --sparse-reference-frame global|relocate  Reference frame (alias: --frame; default: sim/sim-rt=global, real=relocate)
  --simulation-backend mujoco|isaacsim  DDS producer identity; must match simulator (simulation only)
  --controller-mode teleop|planner|offline  Input mode (default: teleop)
                                For offline use scripts/teleop.py start --motion-file PATH to supervise the source.
  --planner-file PATH           MotionBricks ONNX with .targets.npy and .locomotion.json
  --planner-backend motionbricks-tensorrt|motionbricks-onnxruntime
  --motion-data PATH            Reference motion directory (default: deploy/reference)
Additional controller options are forwarded. Legacy requires its matching model files;
reference/reconstructed is only supported by the feedback architecture.
EOF
}
if [[ "$mode" == --help || "$mode" == -h ]]; then usage; exit 0; fi
if [[ "$mode" != sim && "$mode" != sim-rt && "$mode" != real ]]; then
  echo "Usage: $0 {sim|sim-rt} [controller options...] | real NETWORK_INTERFACE [controller options...]" >&2
  exit 2
fi
shift
extra=()
runner=()
if [[ "$mode" == sim || "$mode" == sim-rt ]]; then
  interface=lo
  extra+=(--simulation --disable-crc-check)
  if [[ "$mode" == sim ]]; then
    extra+=(--allow-non-realtime)
  else
    for option in "$@"; do
      case "$option" in
        --allow-non-realtime|--allow-non-realtime=*)
          echo "sim-rt requires realtime scheduling; remove --allow-non-realtime" >&2
          exit 2 ;;
      esac
    done
    runner=(chrt -f 10)
  fi
else
  interface="${1:?Real deployment requires an explicit network interface}"
  [[ "$interface" != lo && "$interface" != sim && "$interface" != -* ]] || { echo "Invalid real interface" >&2; exit 2; }
  shift
  runner=(chrt -f 10)
fi
selection=()
controller=()
motion_data="$deploy_root/reference"
reference_frame=global
if [[ "$mode" == real ]]; then reference_frame=relocate; fi
simulation_backend=""
controller_mode=teleop
planner_file=""
planner_backend=motionbricks-tensorrt
decoder_recipe=""
validate_only=false
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --validate-only) validate_only=true; shift ;;
    --feedback-decoder-recipe)
      [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
      decoder_recipe="$2"; shift 2 ;;
    --feedback-decoder-recipe=*)
      decoder_recipe="${1#*=}"
      [[ -n "$decoder_recipe" ]] || { echo "Missing decoder recipe" >&2; exit 2; }
      shift ;;
    --sparse-reference-frame|--frame)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      reference_frame="$2"; shift 2 ;;
    --sparse-reference-frame=*|--frame=*)
      reference_frame="${1#*=}"; shift ;;
    --simulation-backend)
      [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
      simulation_backend="$2"; shift 2 ;;
    --simulation-backend=*)
      simulation_backend="${1#*=}"
      [[ -n "$simulation_backend" ]] || { echo "Missing value for --simulation-backend" >&2; exit 2; }
      shift ;;
    --checkpoint|--obs-config|--obs-architecture|--error-source|--motion-data)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      if [[ "$1" == --motion-data ]]; then motion_data="$2"; else selection+=("$1" "$2"); fi
      shift 2 ;;
    --checkpoint=*|--obs-config=*|--obs-architecture=*|--error-source=*|--motion-data=*)
      key="${1%%=*}"; value="${1#*=}"
      [[ -n "$value" ]] || { echo "Missing value for $key" >&2; exit 2; }
      if [[ "$key" == --motion-data ]]; then motion_data="$value"; else selection+=("$key" "$value"); fi
      shift ;;
    --controller-mode|--planner-file|--planner-backend)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in
        --controller-mode) controller_mode="$2" ;;
        --planner-file) planner_file="$2" ;;
        --planner-backend) planner_backend="$2" ;;
      esac
      shift 2 ;;
    --controller-mode=*|--planner-file=*|--planner-backend=*)
      case "${1%%=*}" in
        --controller-mode) controller_mode="${1#*=}" ;;
        --planner-file) planner_file="${1#*=}" ;;
        --planner-backend) planner_backend="${1#*=}" ;;
      esac
      shift ;;
    --encoder-file|--encoder-file=*)
      echo "Use --checkpoint to select a matching encoder/decoder pair" >&2; exit 2 ;;
    --motion-file|--motion-file=*)
      echo "Use scripts/teleop.py start --controller-mode offline --motion-file PATH to supervise playback" >&2; exit 2 ;;
    *) controller+=("$1"); shift ;;
  esac
done
case "$decoder_recipe" in
  ""|feedback_diagnostics_opt0_r1|feedback_diagnostics_batch1_opt1_r1|feedback_debug178_batch1_opt1_r1|feedback_copy178_batch1_opt1_r1) ;;
  *) echo "Unsupported feedback decoder recipe: $decoder_recipe" >&2; exit 2 ;;
esac
if [[ "$controller_mode" != teleop && "$controller_mode" != planner && "$controller_mode" != offline && "$controller_mode" != hybrid ]]; then
  echo "Controller mode must be teleop, planner or offline" >&2; exit 2
fi
if [[ "$controller_mode" == planner || "$controller_mode" == hybrid ]]; then
  [[ "$planner_backend" == motionbricks-tensorrt || "$planner_backend" == motionbricks-onnxruntime ]] || { echo "Invalid planner backend" >&2; exit 2; }
  planner_file="$(realpath -m -- "$planner_file")"
  for file in "$planner_file" "$planner_file.targets.npy" "$planner_file.locomotion.json" "$planner_file.tuning.json"; do
    [[ -f "$file" ]] || { echo "Missing planner resource: $file" >&2; exit 2; }
  done
  controller+=(--controller-mode "$controller_mode" --planner-file "$planner_file" --planner-backend "$planner_backend")
elif [[ -n "$planner_file" ]]; then
  echo "--planner-file requires --controller-mode planner" >&2; exit 2
elif [[ "$controller_mode" == offline ]]; then
  controller+=(--controller-mode offline)
fi
if [[ -n "$simulation_backend" ]]; then
  if [[ "$mode" == real || ( "$simulation_backend" != mujoco && "$simulation_backend" != isaacsim ) ]]; then
    echo "--simulation-backend requires sim or sim-rt and mujoco or isaacsim" >&2; exit 2
  fi
  controller+=(--simulation-backend "$simulation_backend")
fi
if [[ "$reference_frame" != global && "$reference_frame" != relocate ]]; then
  echo "Reference frame must be global or relocate" >&2; exit 2
fi
# Preserve caller-relative paths before changing to the deploy directory.
motion_data="$(realpath -m -- "$motion_data")"
binary="$deploy_root/target/release/anchor_g1_controller"
[[ -x "$binary" ]] || { echo "Build first: $release_root/scripts/build_cpp.sh production" >&2; exit 1; }
if [[ "$(uname -m)" == x86_64 && -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt-10.3" ]]; then
  export TensorRT_ROOT="$release_root/.deps/tensorrt-10.3"
fi
if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt" ]]; then
  export TensorRT_ROOT="$release_root/.deps/tensorrt"
fi
: "${TensorRT_ROOT:?Set TensorRT_ROOT to the accepted TensorRT SDK}"
dep_lib="$deploy_root/thirdparty/unitree_sdk2/thirdparty/lib/$(uname -m):$TensorRT_ROOT/lib"
if [[ "$(uname -m)" == x86_64 ]]; then
  dep_lib="$dep_lib:$deploy_root/thirdparty/native/lib:$deploy_root/thirdparty/onnxruntime-linux-x64-1.16.3/lib"
  if [[ -d "$release_root/.deps/cuda12/lib" ]]; then dep_lib="$dep_lib:$release_root/.deps/cuda12/lib"; fi
elif [[ "$(uname -m)" == aarch64 ]]; then
  dep_lib="$dep_lib:${onnxruntime_ROOT:-$deploy_root/thirdparty/onnxruntime-linux-aarch64-1.16.3}/lib"
fi
export LD_LIBRARY_PATH="$dep_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_cmd="${ANCHOR_PYTHON:-$release_root/.venv/bin/python}"
if [[ ! -x "$python_cmd" ]]; then python_cmd=python3; fi
echo "[Deployment] Resolving model files and observation architecture..." >&2
selected="$("$python_cmd" "$deploy_root/scripts/select_policy.py" "${selection[@]}")"
mapfile -t policy <<< "$selected"
model="${policy[0]}"
source_config="${policy[1]}"
echo "[Deployment] Architecture: ${policy[4]}; checkpoint: $model" >&2
echo "[Deployment] Reference frame: $reference_frame" >&2
source_args=()
if [[ "${policy[4]}" == feedback ]]; then source_args+=(--error-source "${policy[5]}"); fi
echo "[Deployment] Starting offline validation before controller startup..." >&2
stage_start=$SECONDS
acceptance_args=()
recipe_args=()
if [[ -n "$decoder_recipe" ]]; then recipe_args+=(--feedback-decoder-recipe "$decoder_recipe"); fi
decoder_recipe="$("$python_cmd" "$deploy_root/scripts/model_runtime_defaults.py" \
  --checkpoint "$model" --config "$source_config" "${recipe_args[@]}")"
if [[ -n "$decoder_recipe" ]]; then
  acceptance_args+=(--feedback-decoder-recipe "$decoder_recipe")
  controller+=(--feedback-decoder-recipe "$decoder_recipe")
fi
if [[ "$mode" == real ]]; then
  acceptance_args+=(--reuse-acceptance-interface "$interface")
else
  acceptance_args+=(--reuse-acceptance-interface auto)
fi
"$python_cmd" "$deploy_root/scripts/validate_feedback_engine.py" \
  --config "$source_config" --checkpoint "$model" --repo-root "$release_root" \
  --encoder-backend tensorrt "${acceptance_args[@]}"
echo "[Deployment] Offline validation completed in $((SECONDS-stage_start))s" >&2
stage_start=$SECONDS
if [[ "$controller_mode" == planner || "$controller_mode" == hybrid ]]; then
  if [[ "$planner_backend" == motionbricks-tensorrt ]]; then
    "$deploy_root/target/release/motionbricks_backend_acceptance" "$planner_file" "$release_root/reports/planner_numeric"
  else
    "$deploy_root/target/release/motionbricks_planner_acceptance" "$planner_file" "$release_root/reports/planner_numeric"
  fi
fi
echo "[Deployment] Binding runtime configuration..." >&2
bound_config="$("$python_cmd" "$deploy_root/scripts/bind_feedback_runtime.py" \
  --config "$source_config" --checkpoint "$model" --repo-root "$release_root" \
  --output-dir "$deploy_root/build-production/runtime_configs" --encoder-backend tensorrt)"
if [[ "$validate_only" == true ]]; then
  echo "[Deployment] VALIDATION ONLY PASS; controller_started=false; motor_commands_sent=false" >&2
  echo "[Deployment] Bound config: $bound_config; decoder recipe: $decoder_recipe; frame: $reference_frame" >&2
  exit 0
fi
echo "[Deployment] Runtime binding completed in $((SECONDS-stage_start))s; starting controller" >&2
# Paths in the original C++ FK parser are relative to the deploy directory.
cd "$deploy_root"
exec "${runner[@]}" "$binary" "$interface" "${policy[3]}" "$motion_data" \
  --encoder-file "${policy[2]}" \
  --obs-config "$bound_config" \
  --input-type zmq --output-type zmq --zmq-host localhost --zmq-port 5556 --managed-control \
  --sparse-reference-frame "$reference_frame" "${source_args[@]}" "${extra[@]}" "${controller[@]}"
