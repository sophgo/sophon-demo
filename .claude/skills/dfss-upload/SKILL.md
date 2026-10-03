---
name: dfss-upload
description: 把模型/数据 zip 上传到 Sophgo dfss 文件服务器 /open/sophon-demo/<SAMPLE>/ 供公开下载。dfss 原生上传不可用，实际用 sftp/scp 走 upfile 账号。说「按照 dfss-upload skill 上传 XXX sample 的模型」即可。
---

# dfss 文件上传

> 目的：把某个 sample 的预编译 bmodel / onnx / 数据集打包成 zip，传到 dfss 服务器，让外部用户通过 `download.sh` 拉取。

## 关键结论（先看这条）

**dfss Python 工具（`python3 -m dfss`）的原生上传（`--upflag`/`--upfile`/`--user`）不可用**——无论怎么传参都会走下载态（"get file from..." / "Cannot download"）。试过 `--upflag`/`--upfile`/`--url`/`--user`/`--force_server`/`--debug`、以及在 `dfss-config.json` 加 `customerUploadAccount` 字段，均失败。

**可用方法：用 `sshpass` + `sftp` 子系统直连同一 upfile 账号的 sftp 端口。** dfss 底层就是 sftp，上传账号同时开了 sftp 服务。

> **⚠️ 2026-09-20 重要变化：该服务器已禁用 SSH exec 通道（`exec request failed on channel 0`），
> `scp` 和 `ssh <host> <cmd>` 远程执行均不可用了。** 上传和远端 `ls`/校验都必须走 sftp 子系统
> （heredoc stdin 传命令，不要用 `-b` 批处理文件——它隐含 BatchMode=yes 会禁密码认证）：
>
> ```bash
> export SSHPASS='<PWD>'
> sshpass -e sftp -P 32022 -o StrictHostKeyChecking=no upfile@172.26.175.10 <<'EOF'
> cd /open/sophon-demo/<SAMPLE>
> put /path/to/local/file.zip
> ls -l
> bye
> EOF
> ```
>
> 注：sftp `ls -l` 显示的字节数可用于校验；远端 md5 无法计算（exec 被禁），公开下载侧
> 抽样比对本地 md5 替代。

## 两种账号

| 用途 | 账号 | 命令形态 | 密码 |
|------|------|----------|------|
| **公开下载**（写进 sample 的 `download.sh`，外网用户用） | `open@sophgo.com`（URL 内嵌，免密） | `python3 -m dfss --url=open@sophgo.com:sophon-demo/<SAMPLE>/<file>.zip` | 无 |
| **内部上传**（维护 sample 时用） | `upfile` @ `172.26.175.10:32022` | `sshpass -e sftp -P 32022 ... upfile@172.26.175.10`（heredoc 传 `put`/`ls` 命令；scp/exec 已被服务器禁用） | 密码见文件 `~/.dfss_upfile_pw`，不写入本文件。**此密码会被运维不定期轮换**：连续认证失败时第一反应是问用户"密码是否变了"（详见常见坑表） |

> 注：上传账号是 Sophgo 内部共享的 sample 发布凭证，不是个人密钥。本 skill 文件已纳入 git 跟踪，密码随之入库——若后续改为私有仓库需注意。

## 服务器目录布局

- 根路径：`/open/sophon-demo/`
- 每个 sample 一个目录：`/open/sophon-demo/<SAMPLE>/`（如 `SAM3/`、`SAM2/`）
- 公开下载 URL 路径段不含 `/open/` 前缀：`open@sophgo.com:sophon-demo/SAM3/XXX.zip`（dfss 自动映射到 `/open/sophon-demo/SAM3/XXX.zip`）

## 权限注意事项（坑）

1. **目录 root 属主 755**：通过 sftp `mkdir` 建出来的目录，属主是 root、模式 755。upfile（uid 998）对目录本身**没有写权限**，因此：
   - **无法 `rm` 目录里的文件**（`Couldn't delete file: Permission denied`）。上传前确认文件名，传错了只能找 root 清。
   - 但能**往目录里写新文件**（上传正常）。
2. **上传后的文件**：属主 998:998，模式 640（`-rw-r-----`）。公开 `open` 账号能读（同 uid 998 或同组 998），所以外网下载正常。
3. **sftp `-b` 批处理模式会禁用密码认证**：`sftp -b batchfile` 隐含 `BatchMode=yes`，导致 sshpass 给的密码被跳过、认证失败。**用 `scp` 或 sftp 交互态（heredoc stdin）传密码，不要用 `-b`。**

## 完整流程（以 SAM3 为例）

### 1. 打包（在 sample 目录的上级做，zip 内顶层是模型目录）

```bash
# 例：只打 f16 交付集
cd /tmp && mkdir -p sam3_pkg/BM1684X_504/vit
cp -L $SAMPLE/models/BM1684X_504/vit/sam3_vit_part{0..4}_f16_1b.bmodel sam3_pkg/BM1684X_504/vit/
# ... 其余文件同理，cp -L 解引用符号链接
cd sam3_pkg && zip -r -q BM1684X_504.zip BM1684X_504/
```

要点：
- `cp -L` 解引用符号链接（grounding decoder 等常有 `.orig` 软链）。
- zip 内顶层就是 `BM1684X_504/`，这样 `unzip -d ../models` 解开后是 `models/BM1684X_504/...`，与 `download.sh` 约定一致。
- **只打交付需要的文件**：f16 bmodel、必要 onnx part + .data、测试图。不要把编译中间产物（.mlir/.npz/.profile/f32/bf16）打进 zip。

### 2. 上传（sftp 方式，scp 已不可用）

```bash
export SSHPASS="$(cat ~/.dfss_upfile_pw)"   # 密码不放命令行/脚本里
HOST=upfile@172.26.175.10
PORT=32022

sshpass -e sftp -P $PORT -o StrictHostKeyChecking=no $HOST <<EOF
cd /open/sophon-demo/SAM3
put BM1684X_504.zip
put BM1688_504.zip
put onnx_504.zip
put datasets.zip
ls -l
bye
EOF
```

### 3. 验证字节数（远端也要走 sftp —— exec 通道已被禁用）

```bash
# 本地
ls -l BM1684X_504.zip
# 远端
sshpass -e sftp -P $PORT -o StrictHostKeyChecking=no $HOST <<EOF
ls -l /open/sophon-demo/SAM3/BM1684X_504.zip
bye
EOF
# 两边 size 必须一致（远端 md5 无法算，靠公开下载抽样比对）
```

### 4. 验证公开下载（关键——确认外网用户能拉到）

```bash
cd /tmp/dfss_dl_test && rm -rf *
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade --quiet
python3 -m dfss --url=open@sophgo.com:sophon-demo/SAM3/datasets.zip
ls -l datasets.zip   # 字节数应与上传前一致
```

公开下载走 `open` 账号、免密，这一步能过就说明 `download.sh` 对外网用户可用。

## download.sh 模板（镜像 SAM2 格式）

```bash
#!/bin/bash
res=$(which unzip); if [ $? != 0 ]; then echo "Please install unzip on your system!"; exit; fi
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade --quiet
scripts_dir=$(dirname $(readlink -f "$0"))
pushd $scripts_dir
# datasets
if [ ! -d "../datasets" ]; then
    python3 -m dfss --url=open@sophgo.com:sophon-demo/<SAMPLE>/datasets.zip
    unzip datasets.zip -d ../; rm datasets.zip
    echo "datasets download!"
else echo "Datasets folder exist! Remove it if you need to update."; fi
# models
if [ ! -d "../models" ]; then
    mkdir ../models
    python3 -m dfss --url=open@sophgo.com:sophon-demo/<SAMPLE>/<ZIP1>.zip; unzip <ZIP1>.zip -d ../models; rm <ZIP1>.zip
    # ... 其余 zip 同理
    echo "models download!"
else echo "Models folder exist! Remove it if you need to update."; fi
popd
```

## 常见坑

| 现象 | 原因 | 解决 |
|------|------|------|
| `dfss --upfile` 总提示 "Please download from open@sophgo.com" | dfss 原生上传不可用 | 改用 sshpass+sftp |
| `scp`/`ssh <cmd>` 报 `exec request failed on channel 0` | 服务器已禁用 exec 通道（2026-09-20 起） | 只能走 sftp 子系统 heredoc |
| `sftp -b batch` 报 "Permission denied (password,publickey)" | `-b` 隐含 BatchMode=yes，禁用密码认证 | 用 scp 或 sftp heredoc stdin |
| sftp 连接报 "Permission denied (password,publickey)"（heredoc 方式、密码确实传了） | **upfile 密码被运维轮换**（历史记录：2026-09-20 一次、2026-10-02 一次，均失联数日） | **重试 1-2 次仍失败就停下，直接问用户"dfss 密码是不是变了"，不要反复试密码或绕路**；拿到新密码后 `printf '<新密码>' > ~/.dfss_upfile_pw && chmod 600 ~/.dfss_upfile_pw` |
| sftp `rm` 报 "Permission denied" | 目录 root 属主 755，upfile 无写权限 | 找 root 清，或上传前就确认好文件名；**覆盖同名旧文件可以**：`put <本地> <远端已有名>` 直接截断重写（文件本身 998 属主有写权限），传错名的冗余文件只能留着 |
| 公开下载 403 / 无权限 | 文件模式不是 640 / 属主不是 998 | 正常上传的文件都是 998:998 640，可读；若不行重新上传 |
| `cp` 软链只拷了链接 | grounding decoder 等是 `.orig` 软链 | `cp -L` 解引用 |

## 环境准备（上传机）

```bash
# sshpass
sudo apt install sshpass   # 或 yum install sshpass
# dfss（仅公开下载验证需要）
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
```
