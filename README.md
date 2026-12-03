# vLLM 投机解码性能建模与自适应验证引擎优化

> **环境**：NVIDIA L40S 48GB (`sm_89`) · `vLLM 0.32.0` · `torch 2.13.0+cu130` · `Qwen3-8B-FP8` (Marlin W8A16) · `DSpark / DFlash / Eagle3`
> 本仓库包含两部分完整可复现资产：**① vLLM 0.32.0 自适应验证（Adaptive Verification）源码缺陷修复、解耦 2D 成本模型重构与 17 臂热机消融验证**；**② 64 臂跨方法/并发/负载受控实测、加性成本建模与选型决策表**。

---

## 一、 核心研发：vLLM 自适应验证源码缺陷修复与解耦 2D 成本模型

详见完整技术报告 [**`av_cost_model_fix/REPORT.md`**](av_cost_model_fix/REPORT.md)、标准补丁 [**`av_cost_model_fix/decoupled_av_v0.32.0.patch`**](av_cost_model_fix/decoupled_av_v0.32.0.patch) 与 5 项全通过单元测试 [**`av_cost_model_fix/test_decoupled_av_cost_model.py`**](av_cost_model_fix/test_decoupled_av_cost_model.py)。

### 1. 定位到的核心引擎缺陷
1. **FULL CUDA Graph 成本剖析忽略上下文长度 Bug**：原版 `dummy_run` 在 `CUDAGraphMode.FULL` 路径无条件传入 `for_capture=True`，导致 `max_seq_len` 被锁死为 `max_model_len`（4096），Target 侧无法感知 `set_dummy_context(context_len)` 的真实 KV 长度（`attn_kv_high` 测出 `0.0 ms`）。修复后恢复真实硬件 KV 读取耗时（`B=1/16/64` 分别为 **`5.09 / 11.47 / 45.67 ms`**）。
2. **单曲线耦合失真与静态 `ctx=8192` 偏差**：原版单曲线剖析默认按 8K 长上下文且混同请求数 $B$ 与总 Token 数 $T$，导致短文本高并发下草稿成本虚高 **+98%**（`19.43 vs 9.82 ms`），且误将裁剪草稿数 $b$ 时不变的 KV 读访存计为 Token 边际成本。

### 2. 解耦 2D 上下文感知成本模型（`DecoupledCostTables`）
启动期分离极小上下文（16 tok）纯 Token 曲线 $V_{\text{tok}}(T)$ 与双上下文锚点（256 / 4088）下的固定项 $D(B,L)+V_{\text{kv}}(B,L)$，在线按 batch 真实平均上下文长度零同步插值，并引入收益滞回防抖门控：

$$\widehat{T}_{\text{step}}(B, L, T) = \widehat{D}(B, L) + \widehat{V}_{\text{kv}}(B, L) + V_{\text{tok}}(T)$$

### 3. 严格热机实测结果（全无 DEBUG、单实例零手工 `ctx` 调参）

| 负载 | 并发 | `off (K=7)` | `orig_AV (v0.32)` | `OUR_2D (g=0)` | `OUR_2D (g=1.5%)` | 核心对比 |
|---|---:|---:|---:|---:|---:|---|
| **GSM8K** (~200t) | 16 | 2387.47 | 2398.09 | 2370.52 | **2443.07** | 较原版 AV **+1.88%**（较 `off` **+2.33%**），`TPOT 6.062 ms` / `ITL 22.20 ms` 全场最优 |
| **GSM8K** (~200t) | 64 | 3717.69 | 4293.94 | **4370.35** | 4282.80 | 纯 2D 模型（`g=0`）较原版 AV **+1.78%**、较 `off` **+17.56%**、反超手工最优 `fixed_K3`（4209）**+3.8%** |
| **Long4K_v2** (~3Kt) | 16 | 896.31 | 982.63 | — | **991.93** | 同实例切至 3K 长文本自动插值，较原版 AV **+0.95%**（较 `off` **+10.67%**） |
| **Arena-Hard** (~27% acc) | 64 | 2302.20 | 2825.31 | — | 2803.21 | 较 `off` **+21.76%**，**TTFT 降低 6.7%**（`543.7 → 507.6 ms`） |
| **Mixed Short+Long** | 16 | 923.60 | 967.54 | — | 962.81 | 短长混合单实例稳定运行（较 `off` **+4.25%**） |

* 单元测试：`pytest -v av_cost_model_fix/test_decoupled_av_cost_model.py` → **5 passed**。

---

## 二、 64 臂跨方法受控评测与加性成本建模

### 快速导航

| 文件 | 是什么 |
|---|---|
| [**`av_cost_model_fix/REPORT.md`**](av_cost_model_fix/REPORT.md) | **源码 Bug 修复、解耦 2D 成本模型与 17 臂热机消融报告** |
| [**`博客_投机解码最优配置是移动的.md`**](博客_投机解码最优配置是移动的.md) | **完整技术博客**（9 章，含全部图表、复现步骤、局限声明） |
| [**`DECISION_TABLE_v4.md`**](DECISION_TABLE_v4.md) | 五张跨方法/并发/负载选型决策表 |
| [**`投机解码对比项目_spec_4090.md`**](投机解码对比项目_spec_4090.md) | 项目全部技术记录与排障日志（v1~v4 演进） |

### 六条核心实测结论（64 臂受控矩阵）

1. **加性成本模型独立验证成功** —— $T_{\text{step}}(K) = \text{bias} + c_1(K+1)$ 留一交叉验证平均绝对偏差 **0.36%**（最大 0.79%），$R^2=0.9939$；纯线性对照 $T=c_1\cdot K$ 的 $R^2=-201.8$ 崩溃 → 加性形式是必要结构。
2. **最优 K 随并发下移**（`c=1 K=7` → `c=64 K=3`）；`c=64` 时 `K=11` 跌至 **0.765×**（比不开投机还慢）。接受长度随并发基本不变（4.08 → 4.11），但边际成本 $c_1$ 暴涨 **41×**（0.158 → 6.503 ms/tok）→ 该调小的是 draft 宽度。
3. **Markov 转移偏置在高并发下决定“能不能用”** —— 利用同路径受控消融，量化出 Markov 偏置贡献 `+12.9%`（`c=1`）→ `+16.2%`（`c=64`），使高并发加速比由负转正（`0.951× → 1.105×`）；接受长度增益 **+18.3%** 与论文 math +16% 吻合。
4. **Eagle3 的收益边界** —— 官方低接受率对话负载（Arena-Hard / MT-Bench / Alpaca，接受率 26.6%–30.2%）上趋近打平（`1.00–1.08×`），接受率低于约 25% 时逐 token draft 开销吃净收益。
5. **长输入负载的关键不是长度，是输出是否依赖输入** —— 同样 ~4K token，语义连续与否让接受率从 `9.6%`（`0.992×`）升至 `17.9%`（`1.378×`）。
6. **源码级排障闭环** —— 定位 `method="dflash"` 接受率仅 `0.2%` 为 `1+N` 与 `N` query 布局语义错配；定位 FA2 不支持自适应验证 varlen CUDA Graph（需 `ALWAYS` 等级）并切换 `TRITON_ATTN` 剥离后端变量（差异 `+0.02%`）。

---

## 三、 目录结构

```text
.
├── README.md                              ← 项目总览
├── av_cost_model_fix/                     ← vLLM 0.32.0 源码补丁、单元测试与 17 臂热机消融验证
│   ├── REPORT.md                          ← 源码优化与热机验证完整报告
│   ├── decoupled_av_v0.32.0.patch         ← 3 个核心文件的标准 unified diff 补丁
│   ├── test_decoupled_av_cost_model.py    ← 5 项 pytest 单元测试
│   ├── run_final_validation.sh            ← 17 臂热机 A/B + 消融一键复现脚本
│   ├── final_validation.log               ← pytest + 完整实测原始日志
│   ├── mixed_short_long.jsonl             ← 短+长 1:1 混合测试集（100 prompts）
│   └── results_final_validation/          ← 17 臂原始 JSON 与 /metrics 快照
├── 博客_投机解码最优配置是移动的.md          ← 9 章完整技术博客
├── DECISION_TABLE_v4.md                   ← 五张选型决策表
├── 投机解码对比项目_spec_4090.md            ← 技术记录与排障日志
├── dspark_kscan_report.txt                ← 加性模型拟合 + 留一交叉验证报告
├── results/                               ← 64 个跨方法/并发/负载原始结果 JSON
├── bench_data/                            ← 测试数据集（gsm8k / arena_hard / mt_bench / alpaca / long_4k_v2 等）
└── scripts/                               ← 61 个实验与数据分析脚本
```

---

## 四、 本地重算与复现

### 1. 本地重算分析（仅需 `numpy`，无需 GPU）

```bash
python scripts/model_validate.py
python scripts/analyze_conc_full.py
python scripts/analyze_conc_methods.py
python scripts/analyze_loads_final.py
python scripts/analyze_conf_sched.py
python scripts/make_decision_table.py
```

*(注：早期分析脚本默认读取远程 `/root/results/...` 路径，本地运行可将路径改为相对路径 `results/...`。)*

### 2. 应用补丁并运行单元测试（vLLM 0.32.0）

```bash
# 在 vLLM v0.32.0 源码或 site-packages 目录应用补丁
patch -p1 < av_cost_model_fix/decoupled_av_v0.32.0.patch

# 运行 5 项单元测试
pytest -v av_cost_model_fix/test_decoupled_av_cost_model.py

# 在 GPU 环境一键跑完 17 臂热机对照与消融验证
bash av_cost_model_fix/run_final_validation.sh
```

### 3. 下载官方低接受率原始数据集（ModelScope 国内直连）

```bash
git clone --depth 1 https://www.modelscope.cn/datasets/AI-ModelScope/arena-hard-auto-v0.1.git scripts/datasets_src/arena_hard
git clone --depth 1 https://www.modelscope.cn/datasets/lmsys/mt_bench_human_judgments.git scripts/datasets_src/mt_bench
git clone --depth 1 https://www.modelscope.cn/datasets/YorickHe/alpaca_data_cleaned.git scripts/datasets_src/alpaca_cleaned
python scripts/build_official_loads.py bench_data scripts/datasets_src
```

---

## 五、 环境与口径声明

* **L40S 量化路径**：`Qwen3-8B-FP8` 为 block-wise 128×128 量化，`cutlass_block_fp8_supported()` 在 `sm_89` 返回 `False`，vLLM 降级为 **Marlin weight-only（W8A16）**；所有对比臂共用同一路径，横向对比严格有效。
* **TPOT vs ITL 口径差异**：TPOT 为平均逐 token 延迟，ITL 为客户端逐 chunk 到达间隔；投机解码将等待集中为块，同时汇报二者以避免掩盖延迟粒度权衡。
* **DFlash 加载路径**：`vLLM 0.32.0` 的原生 DFlash 为 `1+N` 布局，与 DeepSpec checkpoint（`N` 布局、`sample_from_anchor=True`）语义不匹配，故统一通过 `method="dspark"` 加载，形成纯净的 Markov 头受控消融。
