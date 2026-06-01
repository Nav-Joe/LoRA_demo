# LoRA Demo 代码说明文档

本文档梳理 **LoRA_demo** 项目的核心代码结构、数据流与运行链路，覆盖从数据准备、QLoRA 微调、Python 推理到 Ollama 部署的完整流程。

---

## 1. 项目目标与技术栈

| 项目 | 说明 |
|------|------|
| 基座模型 | `Qwen/Qwen2.5-3B-Instruct`（与 Ollama `qwen2.5:3b` 同系列） |
| 微调方式 | QLoRA（4-bit 量化 + LoRA 低秩适配） |
| 训练目标 | 可爱活泼语气，每段回复结尾带「喵~」 |
| 核心依赖 | PyTorch、Transformers、PEFT、TRL、bitsandbytes |
| 部署方式 | Python 推理 / Ollama（GGUF） / Docker |

---

## 2. 整体流程概览

```mermaid
flowchart LR
    A[data/train.jsonl] --> B[prepare_dataset.py]
    B --> C[data/train_chat.jsonl]
    C --> D[train_lora.py]
    E[HF 基座模型] --> D
    D --> F[outputs/lora_adapter]
    F --> G[inference.py]
    F --> H[merge_and_export.py]
    H --> I[outputs/merged_model]
    I --> J[model-f16.gguf]
    J --> K[Modelfile]
    K --> L[ollama create / run]
```

### 阶段划分

| 阶段 | 脚本 | 输入 | 输出 |
|------|------|------|------|
| ① 数据准备 | `prepare_dataset.py` | `train.jsonl` | `train_chat.jsonl` |
| ② 微调训练 | `train_lora.py` | Chat 数据 + HF 基座 | `outputs/lora_adapter/` |
| ③ Python 推理 | `inference.py` | 基座 + LoRA 适配器 | 控制台回复 |
| ④ 合并导出 | `merge_and_export.py` | LoRA 适配器 | safetensors + GGUF + Modelfile |
| ⑤ Ollama 部署 | 系统命令 | Modelfile | `qwen2.5-cat` 本地模型 |

---

## 3. 目录结构

```
LoRA_demo/
├── configs/
│   ├── train_config.yaml          # 训练 / LoRA / 量化超参
│   ├── ollama_qwen25_template.txt # Ollama Chat Template（来自官方 qwen2.5:3b）
│   └── qwen25_3b_modelfile.txt    # 官方 Modelfile 备份（供 extract 脚本使用）
├── data/
│   ├── train.jsonl                # 原始指令数据（instruction/input/output）
│   └── train_chat.jsonl           # 转换后的 Chat 格式（训练用，自动生成）
├── scripts/
│   ├── prepare_dataset.py         # 数据格式转换
│   ├── train_lora.py              # QLoRA 训练主程序
│   ├── inference.py               # LoRA 推理
│   ├── merge_and_export.py        # 合并权重 + GGUF + Modelfile
│   └── extract_ollama_template.py # 从官方 Modelfile 提取 TEMPLATE
├── outputs/                       # 训练产物（git 忽略）
│   ├── lora_adapter/              # LoRA 权重 + tokenizer
│   └── merged_model/              # 合并模型 + GGUF + Modelfile
├── llama.cpp/                     # GGUF 转换工具（需 git clone，git 忽略）
├── venv/                          # Python 虚拟环境
├── setup.ps1                      # Windows 一键初始化
├── run_train.ps1                  # Windows 一键训练
├── Dockerfile                     # Docker 镜像定义
├── docker-compose.yml             # Docker Compose 编排
├── requirements.txt               # Python 依赖
├── README.md                      # 快速上手指南
└── CODE_GUIDE.md                  # 本文档
```

---

## 4. 核心配置文件

### 4.1 `configs/train_config.yaml`

所有训练相关超参集中在此文件，`train_lora.py` 通过 `yaml.safe_load` 读取。

#### model — 基座模型

```yaml
model:
  name: "Qwen/Qwen2.5-3B-Instruct"
  trust_remote_code: true
```

- 首次训练会从 HuggingFace 下载约 6GB 权重，缓存至 `~/.cache/huggingface`
- 与 Ollama 的 `qwen2.5:3b` 属于同一模型家族，但格式不同（HF vs GGUF）

#### lora — LoRA 结构

```yaml
lora:
  r: 8                    # 低秩矩阵的秩，越大表达能力越强，显存也越高
  lora_alpha: 16          # 缩放系数，通常设为 r 的 1~2 倍
  lora_dropout: 0.05
  target_modules:         # 注入 LoRA 的注意力层 + MLP 层
    - q_proj / k_proj / v_proj / o_proj
    - gate_proj / up_proj / down_proj
  task_type: "CAUSAL_LM"
```

**可训练参数量**：约 1500 万 / 31 亿总参数（约 0.48%），这是 LoRA 省显存的关键。

#### quantization — QLoRA 4-bit 量化

```yaml
quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_compute_dtype: "bfloat16"
  bnb_4bit_use_double_quant: true
```

基座权重以 4-bit 加载，仅 LoRA 层以 bf16 参与梯度更新，12GB 显存可安全训练。

#### training — 训练超参（12GB 显存优化）

| 参数 | 值 | 作用 |
|------|-----|------|
| `per_device_train_batch_size` | 1 | 单步 batch，降低峰值显存 |
| `gradient_accumulation_steps` | 8 | 梯度累积，等效 batch=8 |
| `max_seq_length` | 512 | 截断序列长度 |
| `gradient_checkpointing` | true | 以计算换显存 |
| `optim` | paged_adamw_8bit | 8-bit 优化器，进一步省显存 |
| `save_strategy` | epoch | 每 epoch 保存 checkpoint |
| `num_train_epochs` | 3 | 30 条样本下 3 epoch 足够 |

---

## 5. 核心脚本详解

### 5.1 `scripts/prepare_dataset.py` — 数据准备

**职责**：将 Alpaca 风格的 `instruction/input/output` 转为 Qwen2.5 Chat 格式。

#### 输入格式（`data/train.jsonl`）

每行一条 JSON：

```json
{"instruction": "你好，请介绍一下你自己。", "input": "", "output": "你好呀！...喵~"}
```

#### 输出格式（`data/train_chat.jsonl`）

```json
{
  "messages": [
    {"role": "system", "content": "你是一只可爱活泼的小助手...每段回复结尾必须加上「喵~」。"},
    {"role": "user", "content": "你好，请介绍一下你自己。"},
    {"role": "assistant", "content": "你好呀！...喵~"}
  ]
}
```

#### 关键函数

| 函数 | 说明 |
|------|------|
| `SYSTEM_PROMPT` | 全局 system 提示，训练与推理保持一致 |
| `build_user_content()` | 合并 instruction + input 为 user 消息 |
| `to_chat_example()` | 单条 record → messages 结构 |
| `load_jsonl()` | 读取 jsonl 文件 |

#### 运行

```bash
python scripts/prepare_dataset.py
# 可选参数：--input data/train.jsonl --output data/train_chat.jsonl
```

---

### 5.2 `scripts/train_lora.py` — QLoRA 训练（核心）

**职责**：加载 4-bit 基座 → 注入 LoRA → SFT 监督微调 → 保存适配器。

#### 执行流程

```
1. 读取 train_config.yaml
2. 检查 CUDA 可用性
3. 加载 Tokenizer（设置 pad_token = eos_token）
4. BitsAndBytesConfig → 4-bit 加载基座模型
5. prepare_model_for_kbit_training() → 适配 k-bit 训练
6. LoraConfig + get_peft_model() → 注入 LoRA 层
7. 加载 train_chat.jsonl，按 9:1 划分 train/eval
8. apply_chat_template() → 转为模型可训练的 text 字段
9. SFTTrainer.train() → 开始训练
10. save_model() → outputs/lora_adapter/
```

#### 关键代码段

**4-bit 量化加载：**

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_cfg["name"],
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)
```

**Chat Template 应用（与 Qwen2.5 官方格式对齐）：**

```python
def apply_chat_template(example: dict) -> dict:
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,  # 训练时不加 assistant 开头
    )
    return {"text": text}
```

**SFT 训练配置要点：**

```python
SFTConfig(
    eval_strategy="epoch",
    save_strategy="epoch",           # 必须与 eval_strategy 一致
    load_best_model_at_end=True,     # 训练结束加载 eval loss 最低的 checkpoint
    bf16=True,
    max_length=512,
    dataset_text_field="text",
    report_to="none",                # 不上传 wandb 等云端
)
```

#### 输出产物（`outputs/lora_adapter/`）

```
lora_adapter/
├── adapter_config.json    # LoRA 结构配置
├── adapter_model.safetensors  # LoRA 权重（约几十 MB）
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja
└── checkpoint-N/          # 中间 checkpoint（save_total_limit=2 保留最近 2 个）
```

#### Windows 注意事项

脚本开头设置 `PYTHONUTF8=1`，避免 TRL 在 GBK 环境下读取 jinja 模板报错。

#### 运行

```bash
python scripts/train_lora.py
# 可选：--config configs/train_config.yaml --dataset data/train_chat.jsonl
```

---

### 5.3 `scripts/inference.py` — Python 推理

**职责**：加载基座 + LoRA 适配器，进行单次或交互式对话。

#### 模型加载链路

```
AutoModelForCausalLM (4-bit 基座)
    └── PeftModel.from_pretrained(adapter)  # 挂载 LoRA，不合并
        └── model.eval()
```

推理阶段**不合并权重**，LoRA 以增量方式叠加在基座上，显存占用更低。

#### 生成逻辑

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": user_message},
]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,   # 推理时加 <|im_start|>assistant 引导生成
)
outputs = model.generate(
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.05,
)
```

#### 运行

```bash
# 单次测试
python scripts/inference.py --prompt "你好，介绍一下你自己"

# 交互模式
python scripts/inference.py --interactive

# 自定义适配器路径
python scripts/inference.py --adapter outputs/lora_adapter --base-model Qwen/Qwen2.5-3B-Instruct
```

---

### 5.4 `scripts/merge_and_export.py` — 合并与 Ollama 导出

**职责**：将 LoRA 合并进基座 → 转 GGUF → 生成 Ollama Modelfile。

#### 为什么不能直接用 safetensors 导入 Ollama？

| 方式 | 结果 |
|------|------|
| `FROM ./merged_model`（safetensors） | Modelfile 缺少 TEMPLATE → chat 采样崩溃（`Assertion failed: found`） |
| `FROM ./model-f16.gguf`（llama.cpp 转换） | 正常，tokenizer + template 完整 |

#### 执行流程

```
1. merge_lora()
   ├── 加载 fp16 基座（非 4-bit，合并需要全精度）
   ├── PeftModel.from_pretrained(adapter)
   ├── merge_and_unload() → 权重合并到基座
   └── save_pretrained() → outputs/merged_model/model.safetensors

2. convert_to_gguf()
   └── llama.cpp/convert_hf_to_gguf.py → model-f16.gguf（约 6GB）

3. write_modelfile()
   ├── FROM → model-f16.gguf 绝对路径
   ├── TEMPLATE → configs/ollama_qwen25_template.txt（官方 Qwen2.5 格式）
   ├── SYSTEM → 猫娘语气 system prompt
   └── PARAMETER → temperature / top_p / num_ctx
```

#### 关键函数

| 函数 | 说明 |
|------|------|
| `merge_lora()` | fp16 基座 + LoRA → 完整 safetensors |
| `convert_to_gguf()` | 调用 llama.cpp 转为 GGUF F16 |
| `write_modelfile()` | 组装 Ollama Modelfile |

#### 运行

```bash
# 完整流程（合并 + 转 GGUF + 写 Modelfile）
python scripts/merge_and_export.py

# 已合并过，跳过 merge 步骤
python scripts/merge_and_export.py --skip-merge

# 导入 Ollama
ollama rm qwen2.5-cat
ollama create qwen2.5-cat -f outputs/merged_model/Modelfile
ollama run qwen2.5-cat
```

#### 前置依赖（一次性）

```bash
git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
pip install gguf sentencepiece
```

---

### 5.5 `scripts/extract_ollama_template.py` — 辅助工具

从 `configs/qwen25_3b_modelfile.txt`（`ollama show qwen2.5:3b --modelfile` 导出）中提取 `TEMPLATE` 块，写入 `configs/ollama_qwen25_template.txt`。

**用途**：确保自定义 Modelfile 的 Chat Template 与官方 qwen2.5:3b 完全一致，避免格式不匹配导致乱码或崩溃。

```bash
ollama show qwen2.5:3b --modelfile > configs/qwen25_3b_modelfile.txt
python scripts/extract_ollama_template.py
```

---

## 6. 辅助脚本

### 6.1 `setup.ps1` — Windows 环境初始化

```
创建 venv → 安装 PyTorch cu128 → 安装 requirements.txt → 验证 CUDA → prepare_dataset
```

RTX 50 系列（Blackwell sm_120）必须使用 **cu128**，cu126 会导致 `no kernel image` 错误。

### 6.2 `run_train.ps1` — Windows 一键训练

```
设置 PYTHONUTF8=1 → prepare_dataset → train_lora → 检查退出码
```

---

## 7. 数据流与 Chat Template

Qwen2.5 使用 ChatML 格式，训练与推理必须保持一致：

```
<|im_start|>system
{system_prompt}
<|im_start|>user
{user_message}
<|im_start|>assistant
{assistant_reply}
```

| 场景 | `add_generation_prompt` | 说明 |
|------|-------------------------|------|
| 训练 | `False` | 完整对话作为 label，模型学习 assistant 部分 |
| 推理 | `True` | 末尾追加 `<\|im_start\|>assistant\n`，引导模型续写 |

System Prompt 在以下三处保持一致：

1. `prepare_dataset.py` → `SYSTEM_PROMPT`
2. `inference.py` → `SYSTEM_PROMPT`
3. `merge_and_export.py` → Modelfile `SYSTEM`

---

## 8. 模型格式对照

| 格式 | 路径 | 用途 | 大小 |
|------|------|------|------|
| HF 基座 | `~/.cache/huggingface/` | 训练 / 推理加载 | ~6GB |
| LoRA 适配器 | `outputs/lora_adapter/` | 轻量微调权重 | ~60MB |
| HF 合并模型 | `outputs/merged_model/model.safetensors` | 完整微调权重 | ~6GB |
| GGUF F16 | `outputs/merged_model/model-f16.gguf` | Ollama 推理 | ~6GB |
| Ollama 模型 | `~/.ollama/models/` | `ollama run` | ~6GB |

关系链：

```
HF 基座 ──[QLoRA 训练]──→ LoRA 适配器 ──[merge_and_unload]──→ 合并 safetensors
                                                              ──[llama.cpp]──→ GGUF
                                                              ──[Modelfile]──→ Ollama 模型
```

---

## 9. Docker 部署

### 9.1 镜像内容

`Dockerfile` 基于 `nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04`，内置：

- Python 3.10
- PyTorch cu128
- 项目 scripts / configs / data

**不包含**：训练产物（`outputs/`）、HuggingFace 缓存、llama.cpp、Ollama。

### 9.2 Volume 挂载

```yaml
volumes:
  - ./outputs:/app/outputs          # 训练产物持久化到宿主机
  - ./data:/app/data                # 可修改训练数据
  - hf_cache:/app/.cache/huggingface  # HF 模型缓存
```

### 9.3 典型命令

```bash
docker compose build
docker compose run --rm lora-demo python scripts/prepare_dataset.py
docker compose run --rm lora-demo python scripts/train_lora.py
docker compose run --rm lora-demo python scripts/inference.py --prompt "讲个笑话吧"
docker compose run --rm lora-demo python scripts/merge_and_export.py
```

> Docker 内 merge 需要容器内有 llama.cpp；Ollama 部署仍在宿主机执行。

---

## 10. 完整运行链路（推荐顺序）

### 本地 venv 全流程

```powershell
# 0. 初始化（首次）
.\setup.ps1

# 1. 训练
.\run_train.ps1

# 2. Python 推理验证
python scripts/inference.py --interactive

# 3. 导出 Ollama
git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
pip install gguf sentencepiece
python scripts/merge_and_export.py

# 4. Ollama 部署
ollama rm qwen2.5-cat
ollama create qwen2.5-cat -f outputs/merged_model/Modelfile
ollama run qwen2.5-cat
```

### 已有训练产物，仅推理

```powershell
python scripts/inference.py --interactive
# 或
ollama run qwen2.5-cat
```

---

## 11. 常见问题与代码层原因

| 现象 | 根因 | 涉及代码 / 配置 |
|------|------|-------------------|
| `save_strategy` / `eval_strategy` 不匹配 | `load_best_model_at_end=True` 要求两者一致 | `train_lora.py` SFTConfig |
| `KeyError: save_steps` | yaml 已改为 `save_strategy`，脚本未同步 | `train_config.yaml` + `train_lora.py` |
| TRL GBK 编码报错 | Windows 默认 GBK 读 jinja 模板 | 设置 `PYTHONUTF8=1` |
| RTX 5070 Ti `no kernel image` | sm_120 需 cu128+ PyTorch | `setup.ps1` / `requirements.txt` |
| Ollama 500 / runner stopped | safetensors 直接导入缺 TEMPLATE | 必须走 `merge_and_export.py` → GGUF |
| 模型不说「喵~」 | 训练数据不足或 system prompt 不一致 | 扩充 `train.jsonl`，检查三处 SYSTEM_PROMPT |

---

## 12. 扩展指南

### 12.1 增加训练数据

编辑 `data/train.jsonl`，追加行：

```json
{"instruction": "新问题", "input": "", "output": "可爱回复...喵~"}
```

然后重新执行：

```bash
python scripts/prepare_dataset.py
python scripts/train_lora.py
```

### 12.2 调整显存占用

修改 `configs/train_config.yaml`：

- 降低 `max_seq_length`（512 → 384）
- 降低 `num_train_epochs`（3 → 2）
- 降低 `lora.r`（8 → 4）

### 12.3 更换基座模型

同步修改：

1. `configs/train_config.yaml` → `model.name`
2. `scripts/inference.py` → `--base-model` 默认值
3. `scripts/merge_and_export.py` → `--base-model` 默认值
4. `configs/ollama_qwen25_template.txt` → 对应模型的 Chat Template

---

## 13. 依赖说明

| 包 | 用途 |
|----|------|
| `torch` | 深度学习框架（需 cu128 for RTX 50 系列） |
| `transformers` | 加载 Qwen2.5、Tokenizer、Chat Template |
| `peft` | LoRA 注入、合并（`get_peft_model` / `merge_and_unload`） |
| `trl` | SFT 监督微调（`SFTTrainer` / `SFTConfig`） |
| `bitsandbytes` | 4-bit 量化（QLoRA 核心） |
| `accelerate` | 设备映射（`device_map="auto"`） |
| `datasets` | HuggingFace Dataset 加载与划分 |
| `pyyaml` | 读取 `train_config.yaml` |
| `gguf` / `sentencepiece` | llama.cpp GGUF 转换（导出阶段） |

---

## 14. 文件依赖关系图

```mermaid
flowchart TD
    subgraph configs
        TC[train_config.yaml]
        OT[ollama_qwen25_template.txt]
        QM[qwen25_3b_modelfile.txt]
    end

    subgraph data
        TJ[train.jsonl]
        TCJ[train_chat.jsonl]
    end

    subgraph scripts
        PD[prepare_dataset.py]
        TL[train_lora.py]
        INF[inference.py]
        ME[merge_and_export.py]
        ET[extract_ollama_template.py]
    end

    subgraph outputs
        LA[lora_adapter/]
        MM[merged_model/]
        GGUF[model-f16.gguf]
        MF[Modelfile]
    end

    TJ --> PD --> TCJ
    TCJ --> TL
    TC --> TL
    TL --> LA
    LA --> INF
    LA --> ME
    ME --> MM --> GGUF
    OT --> ME
    QM --> ET --> OT
    GGUF --> MF
```

---

*文档版本与项目代码同步。更多快速上手步骤见 [README.md](./README.md)。*
