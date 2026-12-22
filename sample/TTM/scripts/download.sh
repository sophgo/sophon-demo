#!/bin/bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#
#
# Fetch everything the TTM R3 sample needs.
#
# Two groups of assets are available:
#   1) Prebuilt artifacts on Sophgo dfss (open@sophgo.com:sophon-demo/TTM/):
#      models/<CHIP>.tar.gz  -> models/<CHIP>/ttm_r3_<chip>_<prec>_1b.bmodel
#      models/onnx.tar.gz    -> models/onnx/ttm_r3.onnx, ttm_r3_tpu.onnx
#      datasets/test.tar.gz  -> datasets/test/     (64 split windows + loc/scale)
#      datasets/windows.tar.gz -> datasets/windows/ (GIFT-Eval NPZ + metadata)
#      datasets/baseline.tar.gz -> datasets/baseline/ (PyTorch reference NPZ)
#   2) Upstream sources (pinned revisions, needed only to re-export / re-compile):
#      HuggingFace checkpoint, granite-tsfm source, GIFT-Eval data.
#
# Usage: ./download.sh [options]
#   --CV186X      download the CV186X BModels        (models/CV186X)
#   --BM1688      download the BM1688 BModels        (models/BM1688)
#   --BM1684X     download the BM1684X BModels       (models/BM1684X)
#   --onnx        download the exported ONNX graphs  (models/onnx)
#   --dataset     download test windows + GIFT-Eval windows (datasets/test,
#                 datasets/windows)
#   --baseline    download the frozen PyTorch baseline (datasets/baseline)
#   --source      fetch the upstream checkpoint, granite-tsfm source and
#                 GIFT-Eval data from HuggingFace/GitHub (pinned revisions)
#   --all         all of the above
#   (no option)   all prebuilt artifacts: all chips + onnx + dataset + baseline

set -e

scripts_dir=$(dirname $(readlink -f "$0"))
pushd $scripts_dir/..

MODEL_REV=ea17cfd2e3edcaea21eb8dcecd18bf88971482fa
SOURCE_REV=9784d87c6336f43350926bc5672ebc32a8bb8b2b
GIFT_DATA_REV=30841734ac5cfddbd0c3bad6d09d2b6b32becbb0
DFSS_BASE=open@sophgo.com:sophon-demo/TTM

download_cv186x=0
download_bm1688=0
download_bm1684x=0
download_onnx=0
download_dataset=0
download_baseline=0
download_source=0

if [ $# -eq 0 ]; then
    download_cv186x=1
    download_bm1688=1
    download_bm1684x=1
    download_onnx=1
    download_dataset=1
    download_baseline=1
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --CV186X)   download_cv186x=1; shift ;;
        --BM1688)   download_bm1688=1; shift ;;
        --BM1684X)  download_bm1684x=1; shift ;;
        --onnx)     download_onnx=1; shift ;;
        --dataset)  download_dataset=1; shift ;;
        --baseline) download_baseline=1; shift ;;
        --source)   download_source=1; shift ;;
        --all)
            download_cv186x=1
            download_bm1688=1
            download_bm1684x=1
            download_onnx=1
            download_dataset=1
            download_baseline=1
            download_source=1
            shift
            ;;
        -h|--help)
            sed -n '/^# Usage:/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "Invalid option: $1" >&2; exit 1 ;;
    esac
done

# ---- prebuilt artifacts from Sophgo dfss ----
if [ $download_cv186x -eq 1 ] || [ $download_bm1688 -eq 1 ] || \
   [ $download_bm1684x -eq 1 ] || [ $download_onnx -eq 1 ] || \
   [ $download_dataset -eq 1 ] || [ $download_baseline -eq 1 ]; then
    if ! python3 -m dfss --help >/dev/null 2>&1; then
        pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade || {
            echo "dfss is required: pip3 install dfss"
            exit 1
        }
    fi
    mkdir -p models datasets
fi

function fetch_dfss() {
    # $1: remote tar.gz name, $2: directory to extract into, $3: expected top dir
    local name=$1
    local dest=$2
    local top=$3
    if [ -d "$dest/$top" ]; then
        echo "$dest/$top exists, skip."
        return
    fi
    pushd "$dest" > /dev/null
    python3 -m dfss --url=${DFSS_BASE}/${name}
    tar xzf "${name}" && rm -f "${name}"
    echo "$dest/$top downloaded!"
    popd > /dev/null
}

if [ $download_cv186x -eq 1 ]; then
    fetch_dfss CV186X.tar.gz models CV186X
fi
if [ $download_bm1688 -eq 1 ]; then
    fetch_dfss BM1688.tar.gz models BM1688
fi
if [ $download_bm1684x -eq 1 ]; then
    fetch_dfss BM1684X.tar.gz models BM1684X
fi
if [ $download_onnx -eq 1 ]; then
    fetch_dfss onnx.tar.gz models onnx
fi
if [ $download_dataset -eq 1 ]; then
    fetch_dfss test.tar.gz datasets test
    fetch_dfss windows.tar.gz datasets windows
fi
if [ $download_baseline -eq 1 ]; then
    fetch_dfss baseline.tar.gz datasets baseline
fi

# ---- upstream sources (pinned revisions) ----
if [ $download_source -eq 1 ]; then
    if ! python3 -c "import huggingface_hub" 2>/dev/null; then
        echo "huggingface_hub is required: pip3 install huggingface_hub"
        exit 1
    fi
    if ! command -v git >/dev/null 2>&1; then
        echo "git is required: please install git"
        exit 1
    fi

    # Official Apache-2.0 checkpoint (the non-commercial ibm-research/ttm-r3
    # release must not be used for this sample).
    if [ ! -f models/origin/granite-timeseries-ttm-r3/model.safetensors ]; then
        python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "ibm-granite/granite-timeseries-ttm-r3",
    revision="$MODEL_REV",
    local_dir="models/origin/granite-timeseries-ttm-r3",
    allow_patterns=["*.json", "*.safetensors", "README.md"],
)
PY
        echo "model downloaded!"
    else
        echo "models/origin/granite-timeseries-ttm-r3 exists, skip."
    fi

    # R3 decomposed model classes; the transformers build does not ship them.
    if [ ! -d models/origin/granite-tsfm/source/tsfm_public ]; then
        git clone https://github.com/ibm-granite/granite-tsfm.git \
            models/origin/granite-tsfm/source
        git -C models/origin/granite-tsfm/source checkout $SOURCE_REV
        echo "granite-tsfm source downloaded!"
    else
        echo "models/origin/granite-tsfm exists, skip."
    fi

    # Official evaluation data used by the R3 GIFT benchmark.
    for cfg in electricity/H solar/H; do
        if [ ! -d datasets/gift_eval/${cfg} ]; then
            python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "Salesforce/GiftEval",
    repo_type="dataset",
    revision="$GIFT_DATA_REV",
    local_dir="datasets/gift_eval",
    allow_patterns=["${cfg}/*"],
)
PY
            echo "GIFT-Eval ${cfg} downloaded!"
        else
            echo "datasets/gift_eval/${cfg} exists, skip."
        fi
    done
fi

popd
