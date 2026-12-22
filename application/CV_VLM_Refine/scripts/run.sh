#!/bin/bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

set -euo pipefail
export BMRT_CORE_FIXED_NEURON=0

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
app_root="$(cd "${script_dir}/.." && pwd)"
default_deb_backend_lib="/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so"

dry_run=0
forward_args=()

while (($#)); do
  case "$1" in
    --dry-run)
      dry_run=1
      shift
      ;;
    --backend|--backend=*)
      echo "--backend has been removed; CV_VLM_Refine now uses llama.cpp exclusively." >&2
      exit 2
      ;;
    *)
      forward_args+=("$1")
      shift
      ;;
  esac
done

if [[ -n "${LLAMACPP_BACKEND_LIB:-}" ]]; then
  export GGML_BACKEND_PATH="${LLAMACPP_BACKEND_LIB}"
elif [[ -z "${GGML_BACKEND_PATH:-}" ]]; then
  export GGML_BACKEND_PATH="${default_deb_backend_lib}"
fi
export CV84X6_GGML_STATS="${CV84X6_GGML_STATS:-1}"
export CV84X6_GGML_PROFILE="${CV84X6_GGML_PROFILE:-1}"

cmd=(python3 "${app_root}/python/main.py" "${forward_args[@]}")
if ((dry_run)); then
  printf 'backend=llamacpp\n'
  if [[ -n "${LLAMACPP_TRANSPORT:-}" ]]; then
    printf 'LLAMACPP_TRANSPORT=%s\n' "${LLAMACPP_TRANSPORT}"
  elif [[ -n "${LLAMACPP_URL:-}" ]]; then
    printf 'LLAMACPP_TRANSPORT=server\n'
  else
    printf 'LLAMACPP_TRANSPORT=direct\n'
  fi
  if [[ -n "${LLAMACPP_BACKEND_LIB:-}" ]]; then
    printf 'LLAMACPP_BACKEND_LIB=%s\n' "${LLAMACPP_BACKEND_LIB}"
  fi
  printf 'GGML_BACKEND_PATH=%s\n' "${GGML_BACKEND_PATH}"
  printf 'CV84X6_GGML_STATS=%s\n' "${CV84X6_GGML_STATS}"
  printf 'CV84X6_GGML_PROFILE=%s\n' "${CV84X6_GGML_PROFILE}"
  printf 'cmd='
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

exec "${cmd[@]}"
