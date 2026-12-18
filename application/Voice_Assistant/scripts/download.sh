#!/bin/bash
# 下载 Voice_Assistant 需要的模型、配置和测试音频
# 用法: ./scripts/download.sh
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
scripts_dir=$(dirname $(readlink -f "$0"))

pushd $scripts_dir

# 语音识别模型、分词器配置和测试音频由 sample/Qwen3_ASR 的脚本下载
bash ../../sample/Qwen3_ASR/scripts/download.sh cv84x6_06b

# Qwen3.5 语言模型
if [ ! -f "../models/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260914_155714.bmodel" ]; then
    mkdir -p ../models/Qwen3_5
    pushd ../models/Qwen3_5
    python3 -m dfss --url=open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20260914_155714.bmodel
    python3 -m dfss --url=open@sophgo.com:sophon-demo/Qwen3_5/config.zip
    # 部分 SoC 没有 unzip，用 Python 解压
    python3 -c "import zipfile; zipfile.ZipFile('config.zip').extractall('.')"
    rm config.zip
    popd
    echo "Qwen3_5 model download!"
else
    echo "Qwen3_5 model exist! Remove it if you need to update."
fi

# VITS 语音合成模型
if [ ! -f "../models/VITS_CHINESE/vits_chinese_f16.bmodel" ]; then
    mkdir -p ../models/VITS_CHINESE
    pushd ../models/VITS_CHINESE
    python3 -m dfss --url=open@sophgo.com:sophon-demo/VITS_CHINESE/models/bmodel/CV84X6.tar.gz
    tar xf CV84X6.tar.gz && rm CV84X6.tar.gz
    mv */*.bmodel . && rm -rf BM1684X2 CV84X6
    popd
    echo "VITS model download!"
else
    echo "VITS model exist! Remove it if you need to update."
fi

# 测试音频
if [ ! -d "../datasets" ]; then
    mkdir ../datasets
    cp ../../sample/Qwen3_ASR/datasets/asr_zh.wav ../../sample/Qwen3_ASR/datasets/asr_en.wav ../datasets
    echo "Datasets download!"
else
    echo "Datasets folder exist! Remove it if you need to update."
fi

popd
