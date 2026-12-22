#!/bin/bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

# Download public upstream packages. The large benchmark set is opt-in.
set -euo pipefail
target="${1:-all}"
case "${target}" in
  all|cv|datasets|scenes|llamacpp) ;;
  *) echo "Usage: $0 [all|cv|datasets|scenes|llamacpp [--install-deb]]" >&2; exit 2 ;;
esac
shift || true

install_deb=0
if [[ "${target}" == llamacpp ]]; then
  while (($#)); do
    case "$1" in
      --install-deb) install_deb=1; shift ;;
      *) echo "Usage: $0 llamacpp [--install-deb]" >&2; exit 2 ;;
    esac
  done
elif (($#)); then
  echo "Usage: $0 [all|cv|datasets|scenes|llamacpp [--install-deb]]" >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
scratch=""
deb_scratch=""
cleanup() {
  if [[ -n "${scratch}" ]]; then
    rm -rf -- "${scratch}"
  fi
  if [[ -n "${deb_scratch}" ]]; then
    rm -rf -- "${deb_scratch}"
  fi
}
trap cleanup EXIT

fetch_url() {
  local url="$1" dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fSL -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "${dest}" "${url}"
  else
    echo "ERROR: curl or wget is required for --install-deb" >&2
    exit 1
  fi
}

check_llamacpp() {
  local do_install="${1:-0}"
  local release_tag="v1.0.0"
  local release_url="https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/${release_tag}"
  local dl_base="https://github.com/zfsopv/cv84x6-gguf-jit/releases/download/${release_tag}"
  local llama_deb="cv84x6-llama-cpp_1.0.0_arm64.deb"
  local plugin_deb="libggml-cv84x6_1.0.0_arm64.deb"
  local expected_llama_sha="296caeb090e7ad12a84812dec2ac1393b1105ebbdc628efb3f0c4d1ae1f43f26"
  local expected_plugin_sha="19e9db00adee83f47bcd4098c11f03a7afb02a6abca0cfb7724773a9ece85e28"
  local deb_bin="/opt/sophon/cv84x6-llama-cpp/bin/llama-server"
  local deb_lib="/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so"
  local gguf_dir="${root}/models/CV84X6/gguf"
  local cache_dir="${LLAMA_CACHE:-/data/llama-data}"
  local pkg pkg_status file actual_llama_sha actual_plugin_sha

  if ((do_install)); then
    deb_scratch="$(mktemp -d "${root}/.download-deb.XXXXXXXX")"
    fetch_url "${dl_base}/SHA256SUMS" "${deb_scratch}/SHA256SUMS"
    fetch_url "${dl_base}/${llama_deb}" "${deb_scratch}/${llama_deb}"
    fetch_url "${dl_base}/${plugin_deb}" "${deb_scratch}/${plugin_deb}"
    (
      cd "${deb_scratch}"
      sha256sum -c SHA256SUMS
      actual_llama_sha="$(sha256sum "${llama_deb}" | awk '{print $1}')"
      actual_plugin_sha="$(sha256sum "${plugin_deb}" | awk '{print $1}')"
      [[ "${actual_llama_sha}" == "${expected_llama_sha}" ]] || {
        echo "ERROR: ${llama_deb} SHA-256 mismatch (got ${actual_llama_sha})" >&2
        exit 1
      }
      [[ "${actual_plugin_sha}" == "${expected_plugin_sha}" ]] || {
        echo "ERROR: ${plugin_deb} SHA-256 mismatch (got ${actual_plugin_sha})" >&2
        exit 1
      }
      sudo apt-get install -y "./${llama_deb}" "./${plugin_deb}"
    )
    rm -rf -- "${deb_scratch}"
    deb_scratch=""
    echo "OK: installed official cv84x6-gguf-jit ${release_tag} .deb packages."
  fi

  if command -v dpkg-query >/dev/null 2>&1; then
    for pkg in cv84x6-llama-cpp libggml-cv84x6; do
      if pkg_status="$(dpkg-query -W -f='${Status} ${Version}' "${pkg}" 2>/dev/null)" && \
         [[ "${pkg_status}" == install\ ok\ installed* ]]; then
        echo "OK: dpkg ${pkg} (${pkg_status})"
      else
        echo "INFO: dpkg package ${pkg} is not installed."
      fi
    done
  fi

  if [[ -n "${LLAMACPP_SERVER_BIN:-}" && -x "${LLAMACPP_SERVER_BIN}" ]]; then
    echo "OK: llama-server found via LLAMACPP_SERVER_BIN=${LLAMACPP_SERVER_BIN}"
  elif [[ -n "${LLAMACPP_BIN_DIR:-}" && -x "${LLAMACPP_BIN_DIR}/llama-server" ]]; then
    echo "OK: llama-server found via LLAMACPP_BIN_DIR=${LLAMACPP_BIN_DIR}/llama-server"
  elif command -v llama-server >/dev/null 2>&1; then
    echo "OK: llama-server found in PATH ($(command -v llama-server))"
  elif [[ -x "${deb_bin}" ]]; then
    echo "OK: llama-server found at official .deb path ${deb_bin}"
  else
    echo "INFO: llama-server not found (expected ${deb_bin} from ${llama_deb})."
  fi

  if [[ -n "${LLAMACPP_BACKEND_LIB:-}" && -s "${LLAMACPP_BACKEND_LIB}" ]]; then
    echo "OK: libggml-cv84x6.so found via LLAMACPP_BACKEND_LIB=${LLAMACPP_BACKEND_LIB}"
  elif [[ -n "${GGML_BACKEND_PATH:-}" && -s "${GGML_BACKEND_PATH}" ]]; then
    echo "OK: libggml-cv84x6.so found via GGML_BACKEND_PATH=${GGML_BACKEND_PATH}"
  elif [[ -s "${deb_lib}" ]]; then
    echo "OK: libggml-cv84x6.so found at official .deb path ${deb_lib}"
  else
    echo "INFO: libggml-cv84x6.so not found (expected ${deb_lib} from ${plugin_deb})."
  fi

  echo "INFO: official cv84x6-gguf-jit ${release_tag} .deb packages: ${release_url}"
  echo "      Install via: ./scripts/download.sh llamacpp --install-deb"
  echo "      Or manually: sudo apt-get install -y ./${llama_deb} ./${plugin_deb}"
  echo "INFO: GGUF search directories: ${gguf_dir} (fallback LLAMA_CACHE=${cache_dir})"
  for file in \
    Qwen3.5-4B-Q4_K_M.gguf \
    Qwen3.5-4B-mmproj-BF16.gguf \
    Qwen3.5-9B-Q4_K_M.gguf \
    Qwen3.5-9B-mmproj-BF16.gguf; do
    if [[ -s "${gguf_dir}/${file}" ]]; then
      echo "  [FOUND]   ${gguf_dir}/${file}"
    elif [[ -s "${cache_dir}/${file}" ]]; then
      echo "  [FOUND]   ${cache_dir}/${file} (LLAMA_CACHE)"
    else
      echo "  [MISSING] ${gguf_dir}/${file} (and ${cache_dir}/${file})"
    fi
  done
}

if [[ "${target}" == llamacpp ]]; then
  check_llamacpp "${install_deb}"
  exit 0
fi

base="open@sophgo.com:sophon-demo/application/CV_VLM_Refine"
installed=false
scratch="$(mktemp -d "${root}/.download.XXXXXXXX")"
pushd "${scratch}" >/dev/null

# Resolve every path relative to the package root. A partial extraction
# (e.g. a missing manifest or model file) must not suppress the next download.
complete() {
  local dir="$1" file
  shift
  for file in "$@"; do
    [[ -f "${dir}/${file}" && -s "${dir}/${file}" ]] || return 1
  done
  if [[ "$1" == 16scenes/* ]]; then
    local index
    local -a matches
    for index in {02..16}; do
      matches=("${dir}/16scenes/${index}_"*.mp4)
      [[ -s "${matches[0]}" ]] || return 1
    done
  fi
}

# Extract a package in isolation and merge its top-level directory only on success.
fetch() {
  local name="$1" dest="$2" folder="$3"
  local zip="${name}.zip"
  shift 3
  if complete "${dest}/${folder}" "$@"; then
    echo "${name} already downloaded"
    return
  fi
  if [[ "${installed}" == false ]]; then
    python3 -m pip install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade --quiet
    installed=true
  fi
  python3 -m dfss --url="${base}/${zip}"
  mkdir -p "${name}" "${dest}/${folder}"
  if command -v unzip >/dev/null; then
    unzip -q "${zip}" -d "${name}"
  else
    python3 -m zipfile -e "${zip}" "${name}"
  fi
  if ! complete "${name}/${folder}" "$@"; then
    echo "Incomplete package: ${zip}" >&2
    exit 1
  fi
  cp -a "${name}/${folder}/." "${dest}/${folder}/"
  rm -rf -- "${zip}" "${name}"
}

if [[ "${target}" == all || "${target}" == cv ]]; then
  fetch CV84X6_cv "${root}/models" CV84X6 ppyoloe_m_int8_1core_b{8,1}_u8in.bmodel
fi
if [[ "${target}" == all || "${target}" == datasets ]]; then
  fetch datasets "${root}" datasets {1plus3_4b,2plus2_9b}/manifest.json
fi
if [[ "${target}" == scenes ]]; then
  fetch datasets_16scenes_3mbps "${root}" datasets 16scenes/01_station_crowd.mp4
fi
popd >/dev/null
rm -rf -- "${scratch}"
scratch=""

if [[ "${target}" == all ]]; then
  check_llamacpp 0
fi
