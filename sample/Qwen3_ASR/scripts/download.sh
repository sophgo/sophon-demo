#!/bin/bash
# 下载 Qwen3-ASR 的 bmodel、分词器配置和测试音频
# 用法: ./scripts/download.sh [all|cv84x6_06b|cv84x6_1.7b]
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
scripts_dir=$(dirname $(readlink -f "$0"))

# bmodel 在 dfss 上；分词器配置和测试音频来自 LLM-TPU 上游仓库
dfss_url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU
bmodel_06b=qwen3-asr-0.6b_bf16_seq512_cv84x6_1core_static_20261029_124835.bmodel
bmodel_17b=qwen3-asr-1.7b_bf16_seq512_cv84x6_1core_static_20261030_095454.bmodel
github_base=https://raw.githubusercontent.com/sophgo/LLM-TPU/main/models/Qwen3_ASR
config_files="config.json generation_config.json tokenizer_config.json vocab.json merges.txt chat_template.json preprocessor_config.json"
audio_files="asr_zh.wav asr_en.wav"

pushd $scripts_dir

function download_config {
    if [ ! -d "../python/config" ]; then
        mkdir -p ../python/config
        pushd ../python/config
        for f in $config_files; do
            wget -q "$github_base/config/$f" -O $f || { echo "下载 $f 失败"; popd; exit 1; }
        done
        popd
        echo "config download!"
    else
        echo "Config folder exist! Remove it if you need to update."
    fi
}

function download_datasets {
    if [ ! -d "../datasets" ]; then
        mkdir ../datasets
        pushd ../datasets
        for f in $audio_files; do
            wget -q "$github_base/python_demo/$f" -O $f || { echo "下载 $f 失败"; popd; exit 1; }
        done
        popd
        echo "Datasets download!"
    else
        echo "Datasets folder exist! Remove it if you need to update."
    fi
}

# bmodel 文件名与应有的字节数（与服务器一致），用于发现下载中断造成的截断
bmodels="$bmodel_06b:1583431680 $bmodel_17b:4095262720"

# $1 为要下载的 bmodel 文件名
function download_bmodel {
    if [ ! -d "../models/CV84X6" ]; then
        mkdir -p ../models/CV84X6
    fi
    pushd ../models/CV84X6
    for item in $bmodels; do
        name=${item%%:*}
        size=${item##*:}
        if [ "$name" != "$1" ]; then
            continue
        fi
        if [ -f "$name" ] && [ "$(stat -c %s "$name")" = "$size" ]; then
            echo "$name exist!"
            continue
        fi
        rm -f "$name"
        python3 -m dfss --url=$dfss_url/$name
        actual=$(stat -c %s "$name" 2>/dev/null)
        if [ "$actual" != "$size" ]; then
            echo "下载不完整：$name 应为 $size 字节，实际为 $actual 字节，请重新运行"
            popd
            popd
            exit 1
        fi
        echo "$name: $actual bytes"
    done
    popd
    echo "Models download!"
}

case "$1" in
    cv84x6_06b)
        download_bmodel $bmodel_06b
        ;;
    cv84x6_1.7b)
        download_bmodel $bmodel_17b
        ;;
    all|"")
        download_bmodel $bmodel_06b
        download_bmodel $bmodel_17b
        ;;
    *)
        echo "Usage: $0 [all|cv84x6_06b|cv84x6_1.7b]"
        popd
        exit 1
        ;;
esac

download_config
download_datasets

popd
