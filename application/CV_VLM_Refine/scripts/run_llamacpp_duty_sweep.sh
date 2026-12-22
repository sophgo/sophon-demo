#!/bin/bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

# Single-topology (4b 1+3 OR 9b 2+2) llama.cpp + libggml-cv84x6.so benchmark
# and 0%-100% VLM duty-cycle sweep runner tailored for 32 GB CV84X6 boards.
set -euo pipefail
umask 022

usage() {
  cat >&2 <<'EOF'
Usage: run_llamacpp_duty_sweep.sh --profile 4b|9b [options]

Options:
  --profile 4b|9b            Target single topology (4b: 1+3 core 0, 9b: 2+2 cores 0,1)
  --input PATH               Video file, directory, or RTSP URL (repeatable; default: datasets/16scenes)
  --config PATH              Override JSON config (default: configs/cv84x6_<profile>_*.json)
  --out-root DIR             Output directory (default: results/llamacpp_sweep_<profile>)
  --streams N                Input stream count in 1..80 (default: 80)
  --batch 1|8                CV detector batch size (default: 8)
  --dev-id N                 CV84X6 device index (default: 0)
  --peak-seconds N           Full-load peak window seconds (default: 360)
  --duty-seconds N           Per-duty-point window seconds (default: 120)
  --mitigation-seconds N     Per-mitigation A/B trial seconds (default: 120)
  --warmup N                 Warmup seconds before sampling (default: 10)
  --duty-levels "L1 L2 ..."  Space-separated duty percentages (default: "0 10 20 30 40 50 60 70 80 90 100")
  --set-work-mask            Configure VPSS work_mask (default: 8706 for 4b & 9b; override via LLAMACPP_VPSS_WORK_MASK) and restore 4095 on exit
  --skip-quality             Skip fixed 4-image group smoke check
  --skip-peak                Skip 360 s full-load peak window
  --skip-duty                Skip 0%-100% 11-level duty sweep
  --skip-mitigation          Skip CV jitter mitigation A/B trials
  --dry-run                  Print planned runs and commands without executing
  -h, --help                 Show this help message
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
app_root="$(cd "${script_dir}/.." && pwd)"

profile=""
config_path=""
out_root=""
streams=80
batch=8
dev_id=0
peak_seconds=360
duty_seconds=120
mitigation_seconds=120
warmup=10
duty_levels_str="${LLAMACPP_DUTY_LEVELS:-0 10 20 30 40 50 60 70 80 90 100}"
set_work_mask=0
skip_quality=0
skip_peak=0
skip_duty=0
skip_mitigation=0
dry_run=0
inputs=()

while (($#)); do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --profile)
      (($# >= 2)) || { usage; exit 2; }
      profile="$2"
      shift 2
      ;;
    --input)
      (($# >= 2)) || { usage; exit 2; }
      inputs+=("$2")
      shift 2
      ;;
    --config)
      (($# >= 2)) || { usage; exit 2; }
      config_path="$2"
      shift 2
      ;;
    --out-root)
      (($# >= 2)) || { usage; exit 2; }
      out_root="$2"
      shift 2
      ;;
    --streams)
      (($# >= 2)) || { usage; exit 2; }
      streams="$2"
      shift 2
      ;;
    --batch)
      (($# >= 2)) || { usage; exit 2; }
      batch="$2"
      shift 2
      ;;
    --dev-id)
      (($# >= 2)) || { usage; exit 2; }
      dev_id="$2"
      shift 2
      ;;
    --peak-seconds)
      (($# >= 2)) || { usage; exit 2; }
      peak_seconds="$2"
      shift 2
      ;;
    --duty-seconds)
      (($# >= 2)) || { usage; exit 2; }
      duty_seconds="$2"
      shift 2
      ;;
    --mitigation-seconds)
      (($# >= 2)) || { usage; exit 2; }
      mitigation_seconds="$2"
      shift 2
      ;;
    --warmup)
      (($# >= 2)) || { usage; exit 2; }
      warmup="$2"
      shift 2
      ;;
    --duty-levels)
      (($# >= 2)) || { usage; exit 2; }
      duty_levels_str="$2"
      shift 2
      ;;
    --set-work-mask)
      set_work_mask=1
      shift
      ;;
    --skip-quality)
      skip_quality=1
      shift
      ;;
    --skip-peak)
      skip_peak=1
      shift
      ;;
    --skip-duty)
      skip_duty=1
      shift
      ;;
    --skip-mitigation)
      skip_mitigation=1
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ "${profile}" != "4b" && "${profile}" != "9b" ]]; then
  usage
  exit 2
fi

for num in "${streams}" "${peak_seconds}" "${duty_seconds}" "${mitigation_seconds}"; do
  [[ "${num}" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid positive integer: ${num}" >&2; exit 2; }
done
[[ "${warmup}" =~ ^[0-9]+$ ]] || { echo "Invalid warmup: ${warmup}" >&2; exit 2; }
[[ "${dev_id}" =~ ^[0-9]+$ ]] || { echo "Invalid dev_id: ${dev_id}" >&2; exit 2; }
[[ "${batch}" == "1" || "${batch}" == "8" ]] || { echo "Invalid batch: ${batch}" >&2; exit 2; }
((streams >= 1 && streams <= 80)) || { echo "streams must be in 1..80" >&2; exit 2; }

if ((${#inputs[@]} == 0)); then
  inputs=("${app_root}/datasets/16scenes")
fi

case "${profile}" in
  4b)
    topology="1+3"
    vlm_cores="0"
    cv_cores="1,2,3"
    work_mask="${LLAMACPP_VPSS_WORK_MASK:-8706}"
    default_config="${app_root}/configs/cv84x6_4b_1plus3.json"
    manifest="${app_root}/datasets/1plus3_4b/manifest.json"
    default_guard_fps="${LLAMACPP_CV_GUARD_FPS:-150}"
    ;;
  9b)
    topology="2+2"
    vlm_cores="0,1"
    cv_cores="2,3"
    work_mask="${LLAMACPP_VPSS_WORK_MASK:-8706}"
    default_config="${app_root}/configs/cv84x6_9b_2plus2.json"
    manifest="${app_root}/datasets/2plus2_9b/manifest.json"
    default_guard_fps="${LLAMACPP_CV_GUARD_FPS:-110}"
    ;;
esac

[[ "${work_mask}" =~ ^[0-9]+$ ]] || { echo "Invalid LLAMACPP_VPSS_WORK_MASK: ${work_mask}" >&2; exit 2; }

config_path="${config_path:-${default_config}}"
out_root="${out_root:-${app_root}/results/llamacpp_sweep_${profile}}"

default_deb_backend_lib="/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so"
effective_backend_lib="${LLAMACPP_BACKEND_LIB:-${GGML_BACKEND_PATH:-${default_deb_backend_lib}}}"
export GGML_BACKEND_PATH="${effective_backend_lib}"
if [[ -n "${LLAMACPP_BACKEND_LIB:-}" ]]; then
  export LLAMACPP_BACKEND_LIB
fi
export CV84X6_CORE_LIST="${vlm_cores}"
export CV84X6_GGML_STATS="${CV84X6_GGML_STATS:-1}"
export CV84X6_GGML_PROFILE="${CV84X6_GGML_PROFILE:-1}"

resolve_vpss_work_mask_path() {
  if [[ -n "${VPSS_WORK_MASK_PATH:-}" ]]; then
    printf '%s\n' "${VPSS_WORK_MASK_PATH}"
  elif [[ -f /sys/module/soph_vpss/parameters/work_mask ]]; then
    printf '%s\n' /sys/module/soph_vpss/parameters/work_mask
  elif [[ -f /sys/module/cv186x_vpss/parameters/work_mask ]]; then
    printf '%s\n' /sys/module/cv186x_vpss/parameters/work_mask
  else
    printf '%s\n' /sys/module/soph_vpss/parameters/work_mask
  fi
}
mask_path="$(resolve_vpss_work_mask_path)"
apply_mask() {
  local val="$1"
  if [[ -w "${mask_path}" ]]; then
    echo "${val}" > "${mask_path}"
  else
    echo "${val}" | sudo -n tee "${mask_path}" >/dev/null
  fi
}

if ((!dry_run)); then
  if [[ ! -s "${effective_backend_lib}" ]]; then
    echo "Missing backend lib: ${effective_backend_lib} (install cv84x6-gguf-jit v1.0.0 .deb packages from https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0)" >&2
    exit 1
  fi
  [[ -f "${config_path}" ]] || { echo "Missing config: ${config_path}" >&2; exit 1; }
  mkdir -p -- "${out_root}"
  if ((set_work_mask)); then
    [[ -f "${mask_path}" ]] || { echo "Missing work_mask node: ${mask_path}" >&2; exit 1; }
    trap 'apply_mask 4095 || true' EXIT
    trap 'exit 130' INT TERM HUP
    apply_mask "${work_mask}"
  fi
fi

run_quality() {
  local name="${profile}_quality"
  local -a cmd=(
    bash "${script_dir}/run.sh"
    --config "${config_path}"
    --dev_id "${dev_id}"
    group "${manifest}"
  )
  printf 'stage=quality name=%s profile=%s topology=%s vlm_cores=%s cv_cores=%s work_mask=%s backend_lib=%s cmd=' \
    "${name}" "${profile}" "${topology}" "${vlm_cores}" "${cv_cores}" "${work_mask}" "${effective_backend_lib}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  if ((!dry_run)); then
    mkdir -p -- "${out_root}/${name}"
    "${cmd[@]}" > "${out_root}/${name}/group.json"
  fi
}

run_benchmark() {
  local stage="$1"
  local name="$2"
  local secs="$3"
  local duty="$4"
  local vlm_cpus="${5:-}"
  local cv_cpus="${6:-}"
  local vlm_nice="${7:-0}"
  local guard_fps="${8:-0}"

  local -a cmd=(
    bash "${script_dir}/run.sh"
    --config "${config_path}"
    --dev_id "${dev_id}"
    benchmark
    --input "${inputs[@]}"
    --streams "${streams}"
    --batch "${batch}"
    --seconds "${secs}"
    --warmup "${warmup}"
    --vlm-duty-pct "${duty}"
    --vlm-cv-guard-fps "${guard_fps}"
    --vlm-cv-guard-sleep-ms "${LLAMACPP_CV_GUARD_SLEEP_MS:-50}"
    --vlm-nice "${vlm_nice}"
    --output "${out_root}/${name}"
  )
  if [[ -n "${vlm_cpus}" ]]; then
    cmd+=(--vlm-cpu-cores "${vlm_cpus}")
  fi
  if [[ -n "${cv_cpus}" ]]; then
    cmd+=(--cv-cpu-cores "${cv_cpus}")
  fi

  printf 'stage=%s name=%s profile=%s topology=%s vlm_cores=%s cv_cores=%s work_mask=%s streams=%s seconds=%s duty=%s vlm_cpus=%s cv_cpus=%s vlm_nice=%s guard_fps=%s cmd=' \
    "${stage}" "${name}" "${profile}" "${topology}" "${vlm_cores}" "${cv_cores}" "${work_mask}" \
    "${streams}" "${secs}" "${duty}" "${vlm_cpus:-none}" "${cv_cpus:-none}" "${vlm_nice}" "${guard_fps}"
  printf '%q ' "${cmd[@]}"
  printf '\n'

  if ((!dry_run)); then
    LLAMACPP_PROFILE_OUT="${out_root}/${name}/vlm_profile.json" "${cmd[@]}"
  fi
}

if ((!skip_quality)); then
  run_quality
fi

if ((!skip_peak)); then
  run_benchmark peak "${profile}_peak_${peak_seconds}s" "${peak_seconds}" 100
fi

if ((!skip_duty)); then
  read -r -a duty_levels <<< "${duty_levels_str}"
  for duty in "${duty_levels[@]}"; do
    run_benchmark duty "${profile}_duty_${duty}pct" "${duty_seconds}" "${duty}"
  done
fi

if ((!skip_mitigation)); then
  read -r -a mit_duties <<< "${LLAMACPP_MITIGATION_DUTIES:-20 50 100}"
  vlm_cpu_pin="${LLAMACPP_MITIGATION_VLM_CPUS:-6-7}"
  cv_cpu_pin="${LLAMACPP_MITIGATION_CV_CPUS:-0-5}"
  mit_nice="${LLAMACPP_MITIGATION_VLM_NICE:-5}"
  for duty in "${mit_duties[@]}"; do
    run_benchmark mitigation "${profile}_mit_base_${duty}pct" "${mitigation_seconds}" "${duty}" "" "" 0 0
    run_benchmark mitigation "${profile}_mit_opt_${duty}pct" "${mitigation_seconds}" "${duty}" \
      "${vlm_cpu_pin}" "${cv_cpu_pin}" "${mit_nice}" "${default_guard_fps}"
  done
fi
