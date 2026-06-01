# LoRA 微调 Demo — Qwen2.5:3b 可爱猫娘语气

基于 **Qwen2.5-3B-Instruct**（与 Ollama `qwen2.5:3b` 同系列）的本地 QLoRA 微调示例。  
训练目标：对话语气可爱活泼，**每段回复结尾必须加上「喵~」**。

> 所有训练与模型文件均保存在本地，不上传云端。

> 详细代码说明见 [CODE_GUIDE.md](./CODE_GUIDE.md)（数据流、核心脚本、配置项、部署链路）。

---

## 硬件要求

| 项目 | 说明 |
|------|------|
| GPU | NVIDIA RTX 5070 Ti Laptop 12GB（本项目已按此配置） |
| 显存占用 | 约 6–9 GB（4-bit QLoRA + batch=1） |
| CUDA | 12.6+（RTX 5070 Ti 需 **cu128/cu130** 版 PyTorch，见下方说明） |
| Python | 3.10+（本地）/ 3.10（Docker） |

---

## 项目结构

```
LoRA_demo/
├── configs/train_config.yaml   # 训练超参（12GB 显存安全值）
├── data/train.jsonl            # 原始指令数据
├── scripts/
│   ├── prepare_dataset.py      # 转为 Chat 格式
│   ├── train_lora.py           # QLoRA 训练
│   ├── inference.py            # 加载 LoRA 推理
│   └── merge_and_export.py     # 合并权重 + 生成 Ollama Modelfile
├── outputs/                    # 训练输出（git 忽略）
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 快速开始（本地 venv）

### 1. 创建虚拟环境

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"   # 避免 trl 在 Windows 下 GBK 编码报错
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖（PyTorch CUDA 12.6+）

**RTX 5070 Ti / 5080 / 5090（Blackwell sm_120）必须使用 cu128 或 cu130：**

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**RTX 30/40 系列（Ada/Ampere）可使用 cu126：**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

验证 GPU：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

### 3. 准备数据

```bash
python scripts/prepare_dataset.py
```

生成 `data/train_chat.jsonl`（30 条可爱语气样本，可自行扩充）。

### 4. 开始训练

```powershell
# Windows 推荐一键脚本
.\run_train.ps1
```

或手动执行：

```bash
python scripts/prepare_dataset.py
python scripts/train_lora.py
```

训练完成后，LoRA 适配器保存在 `outputs/lora_adapter/`。

**预计耗时：** 约 5–15 分钟（取决于 GPU 与 epoch 数）。

### 5. 本地推理测试

单次测试：

```bash
python scripts/inference.py --prompt "你好，介绍一下你自己"
```

交互对话：

```bash
python scripts/inference.py --interactive
```

### 6. 合并权重并导入 Ollama

> **重要：** 请勿直接用 `FROM ./outputs/merged_model`（safetensors）导入 Ollama，会导致 chat 模式崩溃。必须先转为 **GGUF**。

首次导出需克隆 llama.cpp（一次性）：

```bash
git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
pip install gguf sentencepiece
```

合并 LoRA 并转换为 GGUF + Modelfile：

```bash
python scripts/merge_and_export.py
# 若已合并过，可跳过 merge：
python scripts/merge_and_export.py --skip-merge
```

按提示重建 Ollama 模型：

```bash
ollama rm qwen2.5-cat
ollama create qwen2.5-cat -f outputs/merged_model/Modelfile
ollama run qwen2.5-cat
```

---

## Docker 部署

> 需要已安装 [Docker](https://docs.docker.com/get-docker/) 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

### 构建镜像

```bash
docker compose build
```

### 准备数据

```bash
docker compose run --rm lora-demo python scripts/prepare_dataset.py
```

### 训练（挂载本地 outputs 目录）

```bash
docker compose run --rm lora-demo python scripts/train_lora.py
```

### 推理

```bash
docker compose run --rm lora-demo python scripts/inference.py --prompt "讲个笑话吧"
```

### 合并导出

```bash
docker compose run --rm lora-demo python scripts/merge_and_export.py
```

训练产物通过 volume 映射到宿主机 `./outputs`，不会上传云端。

---

## 训练配置说明（12GB 显存优化）

`configs/train_config.yaml` 中的关键参数：

| 参数 | 值 | 说明 |
|------|-----|------|
| `load_in_4bit` | true | QLoRA 4-bit 量化，大幅节省显存 |
| `per_device_train_batch_size` | 1 | 单卡 batch=1 |
| `gradient_accumulation_steps` | 8 | 等效 batch=8 |
| `max_seq_length` | 512 | 限制序列长度 |
| `gradient_checkpointing` | true | 以计算换显存 |
| `lora.r` | 8 | LoRA 秩，平衡效果与显存 |

如需进一步降低显存，可将 `max_seq_length` 改为 `384`，或 `num_train_epochs` 改为 `2`。

---

## 自定义训练数据

编辑 `data/train.jsonl`，每行一条 JSON：

```json
{"instruction": "用户问题", "input": "", "output": "可爱活泼的回答，结尾必须有喵~"}
```

然后重新执行：

```bash
python scripts/prepare_dataset.py
python scripts/train_lora.py
```

建议 output 字段**每条都以「喵~」结尾**，强化微调效果。

---

## 与 Ollama qwen2.5:3b 的关系

| 组件 | 说明 |
|------|------|
| Ollama `qwen2.5:3b` | 本地推理用的 GGUF 格式 |
| HuggingFace `Qwen/Qwen2.5-3B-Instruct` | 训练用的同源基座模型 |
| LoRA 适配器 | 仅几 MB～几十 MB，训练后合并可再导入 Ollama |

微调流程：**HF 基座 → QLoRA 训练 → 合并 → Ollama Modelfile → 本地 `ollama create`**

---

## 常见问题

**Q: Ollama 报 500 / model runner stopped？**  
A: 不要用 safetensors 直接 `ollama create`。请按 README 第 6 步用 llama.cpp 转 GGUF 后重建模型。

**Q: RTX 5070 Ti 报 sm_120 / no kernel image？**  
A: 需安装 cu128 版 PyTorch（见上方安装说明），cu126 不支持 Blackwell 架构。

**Q: 显存不足 (OOM)？**  
A: 确认无其他占 GPU 的程序；将 `max_seq_length` 降至 384；关闭浏览器硬件加速等。

**Q: 模型没有说「喵~」？**  
A: 增加训练数据条数、延长 epoch，或在 system prompt 中强调；推理时 `temperature` 可设为 0.7。

**Q: 首次运行很慢？**  
A: 需从 HuggingFace 下载约 6GB 基座模型，缓存至 `~/.cache/huggingface`。

**Q: 能否直接用 Ollama 的模型文件训练？**  
A: Ollama 使用 GGUF，不支持直接 LoRA 训练；请使用 HF 格式基座，训练后再导入 Ollama。

---

## 许可证

本项目 demo 代码仅供学习参考。Qwen2.5 模型使用请遵循 [Qwen 官方许可](https://github.com/QwenLM/Qwen2.5)。
