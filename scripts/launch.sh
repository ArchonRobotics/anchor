#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

# Shared defaults for the per-platform entry points; supervision stays in teleop.py.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="${1:?Expected platform}"
preset="${2:?Expected model preset}"
source="${3:?Expected input source}"
shift 3

show_help=false
for argument in "$@"; do
  [[ "$argument" != --help && "$argument" != -h ]] || show_help=true
done
if "$show_help"; then
  echo "Usage: scripts/$target/${preset}_${source}.sh $([[ "$target" == real ]] && echo 'NETWORK_INTERFACE ')[options...]"
  echo 'Options override defaults: --frame global|relocate, --checkpoint PATH,'
  echo '  --motion-file PATH (offline), --planner-file PATH (planner), --scaler-config PATH (teleop).'
  if [[ "$preset" == anchor_1_release_v0* && "$source" == offline ]]; then
    echo 'Offline library: --list-motions (no interface needed), --motion ID|NAME|SLUG,'
    echo '  --motion-library DIR. On real hardware, choose after manual standing.'
    echo '  --motion-file PATH bypasses the library. --validate-only never starts control.'
  fi
  echo 'Platform, input source and network interface are fixed by this entry point.'
  echo 'Relative paths are relative to the repository root. Full option list:'
  exec "$root/run.sh" scripts/teleop.py start --help
fi

# Forward selection to the supervisor, which owns the staged real offline UI.
# Listing and validation-only never start a controller.
library_options=()
motion_key=""
list_motions=false
explicit_motion=false
if [[ "$preset" == anchor_1_release_v0* && "$source" == offline ]]; then
  forwarded=()
  while (( $# )); do
    case "$1" in
      --motion|--motion-library|--motion-file)
        if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
          echo "Missing value for $1" >&2; exit 2
        fi
        case "$1" in
          --motion) motion_key="$2" ;;
          --motion-library) library_options=(--library "$2") ;;
          --motion-file) explicit_motion=true; forwarded+=("$1" "$2") ;;
        esac
        shift 2 ;;
      --motion=*) motion_key="${1#*=}"; [[ -n "$motion_key" ]] || { echo 'Empty --motion' >&2; exit 2; }; shift ;;
      --motion-library=*) library_options=(--library "${1#*=}"); shift ;;
      --motion-file=*) explicit_motion=true; forwarded+=("$1"); shift ;;
      --list-motions) list_motions=true; shift ;;
      *) forwarded+=("$1"); shift ;;
    esac
  done
  set -- "${forwarded[@]}"
  if { [[ -n "$motion_key" ]] && "$explicit_motion"; } ||
     { "$list_motions" && { [[ -n "$motion_key" ]] || "$explicit_motion"; }; }; then
    echo 'Use only one of --list-motions, --motion or --motion-file.' >&2; exit 2
  fi
  if "$list_motions"; then
    exec "$root/run.sh" scripts/offline_library.py "${library_options[@]}" --list
  fi
fi

case "$target" in
  mujoco|isaac_sim)
    simulator=mujoco
    [[ "$target" != isaac_sim ]] || simulator=isaacsim
    fixed=(--mode sim --simulator "$simulator" --interface lo)
    frame=global ;;
  real)
    interface="${1:-}"
    if [[ -z "$interface" || "$interface" == -* || "$interface" == lo || "$interface" == lo0 ]]; then
      echo "Usage: scripts/real/${preset}_${source}.sh NETWORK_INTERFACE [options...]" >&2
      exit 2
    fi
    shift
    fixed=(--mode real --simulator mujoco --interface "$interface")
    frame=relocate ;;
  *) echo "Unknown platform: $target" >&2; exit 2 ;;
esac

case "$preset" in
  anchor0)
    policy=(--checkpoint "$root/policy/anchor0_g1/model_step_059000" --obs-architecture legacy) ;;
  anchor_1_release_v0|anchor_1_release_v0_reference|anchor_1_release_v0_reconstruct)
    feedback=reference
    [[ "$preset" != *_reconstruct ]] || feedback=reconstructed
    policy=(--checkpoint "$root/policy/anchor_1_release_v0" --obs-architecture feedback --error-source "$feedback") ;;
  anchor1_reconstruct|anchor1_reference|super-anchor1_reconstruct|super-anchor1_reference)
    feedback=reconstructed
    [[ "$preset" != *_reference ]] || feedback=reference
    policy=(--checkpoint "$root/policy/super-anchor1" --obs-architecture feedback --error-source "$feedback") ;;
  *) echo "Unknown model preset: $preset" >&2; exit 2 ;;
esac

input=()
controller_source="$source"
source_fixed=()
case "$source" in
  planner) input=(--planner-file "$root/artifacts/planner/motionbricks/mmm_v6_g1_fp32_trt103.onnx") ;;
  offline)
    if [[ "$preset" == anchor_1_release_v0* ]]; then
      if ! "$explicit_motion"; then
        library_path="$root/data/offline/anchor_1_release_v0"
        [[ ${#library_options[@]} -eq 0 ]] || library_path="${library_options[1]}"
        input=(--motion-library "$library_path")
        [[ -z "$motion_key" ]] || input+=(--motion "$motion_key")
      fi
    else
      input=(--motion-file "$root/data/offline/pico/467934a8f194d951980b/hprime.npz")
    fi ;;
  teleop) source_fixed=(--teleop-source pico) ;;
  pnl) controller_source=teleop; source_fixed=(--teleop-source pnl) ;;
  *) echo "Unknown input source: $source" >&2; exit 2 ;;
esac

# Release teleoperation keeps both reference producers loaded in one session.
if [[ "$preset" == anchor_1_release_v0* && "$controller_source" == teleop ]]; then
  controller_source=hybrid
  input=(--planner-file "$root/artifacts/planner/motionbricks/mmm_v6_g1_fp32_trt103.onnx")
fi

# Apply fixed routing last, so forwarded options cannot send a simulation to hardware.
exec "$root/run.sh" scripts/teleop.py start "${policy[@]}" --frame "$frame" \
  "${input[@]}" "$@" "${fixed[@]}" --controller-mode "$controller_source" "${source_fixed[@]}"
