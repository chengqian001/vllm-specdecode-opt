# vLLM 0.32.0 自适应验证（Adaptive Verification）成本模型根因修复与热机实测报告

> **硬件与环境**：NVIDIA L40S 48GB (`sm_89`) · `vLLM 0.32.0` · `torch 2.13.0+cu130` · `Qwen3-8B-FP8` (Marlin W8A16) + `DSpark` (`K=7`, `TRITON_ATTN`)
> **实验严谨性保证**：全臂关闭 `VLLM_LOGGING_LEVEL=DEBUG`，每个 Server 启动后统一执行 10 条热机 Warmup（`c=10`, `output-len=32`），消除冷启动 Triton/Inductor JIT 偏差。

---

## 一、 定位到的三个引擎级源码根因

1. **FULL CUDA Graph 剖析忽略 `context_len` Bug（`vllm/v1/worker/gpu/model_runner.py:1897, 1925`）**
   - 原版在 `dummy_run` + `CUDAGraphMode.FULL` 路径无条件传入 `for_capture=True`，导致 `model_states/default.py:197` 将 `max_seq_len` 强行覆写为 `self.max_model_len`（4096），使 Target 侧 FULL Graph 剖析无法感知 `set_dummy_context(context_len)` 的真实 KV 长度（`attn_kv_high` 测出 `0.0 ms`）。
   - **修复**：改为 `for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL and not context_len`。修复后，Target 侧 `attn_kv_high`（`ctx=4088`）立即恢复为真实硬件 KV 读取耗时（`B=1/16/64` 分别为 **`5.09 / 11.47 / 45.67 ms`**）。

2. **单曲线混同请求数 $B$ 与总 Token 数 $T$，叠加静态默认 `ctx=8192` 失真（`adaptive_verification.py`）**
   - 原版 `batches_to_profile()` 用 `num_reqs = min(T, max_num_reqs)` 扫单条曲线，且默认 `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=8192`（clamped 4088）。
   - 导致两大偏差：① 短文本高并发下 `draft_cost[64]` 虚高 **+98%**（`19.43 ms` vs 真实短文本 `9.82 ms`）；② 误将本不随裁剪变化量 $b$ 改变的 Attention KV 读取量算成 Token 边际成本。

3. **滞后 1 步置信度估算下的边际抖动误裁**
   - 在线预算选择基于上一轮异步 D2H 的 stale confidences；在预期净收益极小（< 1.5%）的边界步，微小噪声即可触发无效裁剪。

---

## 二、 解决方案：解耦 2D 上下文感知成本模型（`DecoupledCostTables`）

改动文件见 [decoupled_av_v0.32.0.patch](decoupled_av_v0.32.0.patch)（仅 3 个核心文件：`async_utils.py`、`model_runner.py`、`adaptive_verification.py`），以及 5 项全绿单元测试 [test_decoupled_av_cost_model.py](test_decoupled_av_cost_model.py)。

$$\widehat{T}_{\text{step}}(B, L, T) = \underbrace{\widehat{D}(B, L) + \widehat{V}_{\text{kv}}(B, L)}_{\text{固定项（随请求数 } B \text{ 与真实平均上下文 } L \text{ 插值，裁剪 } b \text{ 时不变）}} + \underbrace{V_{\text{tok}}(T)}_{\text{纯 Token 权重+GEMM+图桶成本}}$$

实测标定参数（L40S 零手工调参自动产出）：
- `draft_low (ctx=256)`: `{B=1: 5.18, B=16: 5.54, B=64: 9.82}` ms
- `draft_high (ctx=4088)`: `{B=1: 5.55, B=16: 7.37, B=64: 19.43}` ms
- `attn_kv_low (ctx=256)`: `{B=1: 0.52, B=16: 0.72, B=64: 2.89}` ms
- `attn_kv_high (ctx=4088)`: `{B=1: 5.09, B=16: 11.47, B=64: 45.67}` ms
- `pure_verify (ctx=16)`: `{T=16: 9.51, T=64: 11.38, T=128: 20.10, T=256: 29.79, T=512: 48.10}` ms

---

## 三、 严格热机 A/B 与组件消融实测矩阵（17 臂全量数据）

| 负载 | 并发 | 方案 | 吞吐 (tok/s) | 相对原版 AV | 相对 `off(K=7)` | TTFT (ms) | TPOT (ms) | ITL (ms) | Drafted | 接受率 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSM8K** (~200t) | 16 | `off (K=7)` | 2387.47 | -0.44% | +0.00% | 97.20 | 6.107 | 24.50 | 87,598 | 44.48% |
| **GSM8K** | 16 | `orig_AV (v0.32)` | 2398.09 | +0.00% | +0.44% | 89.54 | 6.196 | 23.12 | 94,276 | 40.27% |
| **GSM8K** | 16 | `OUR_2D (g=0)` | 2370.52 | -1.15% | -0.71% | 88.15 | 6.258 | 22.60 | 97,447 | 38.52% |
| **GSM8K** | **16** | **`OUR_2D (g=1.5%)`** | **2443.07** | **+1.88%** | **+2.33%** | **88.73** | **6.062** | **22.20** | 96,082 | 39.25% |
| **GSM8K** (~200t) | 64 | `off (K=7)` | 3717.69 | -13.42% | +0.00% | 247.44 | 14.833 | 58.89 | 88,515 | 43.88% |
| **GSM8K** | 64 | `orig_AV (v0.32)` | 4293.94 | +0.00% | +15.50% | 205.60 | 12.838 | 49.48 | 91,224 | 42.09% |
| **GSM8K** | **64** | **`OUR_2D (g=0)`** | **4370.35** | **+1.78%** | **+17.56%** | **208.97** | **12.627** | **47.89** | 92,729 | 41.13% |
| **GSM8K** | 64 | `OUR_2D (g=1.5%)` | 4282.80 | -0.26% | +15.20% | 225.58 | 12.775 | 48.77 | 92,120 | 41.55% |
| **Long4K_v2** (~3Kt) | 16 | `off (K=7)` | 896.31 | -8.78% | +0.00% | 218.03 | 15.407 | 33.77 | 45,213 | 17.42% |
| **Long4K_v2** | 16 | `orig_AV (v0.32)` | 982.63 | +0.00% | +9.63% | 239.00 | 13.666 | 28.85 | 46,956 | 16.24% |
| **Long4K_v2** | **16** | **`OUR_2D (g=1.5%)`** | **991.93** | **+0.95%** | **+10.67%** | 250.03 | **13.587** | 29.07 | 46,333 | 16.67% |
| **Arena-Hard** (~27% acc) | 64 | `off (K=7)` | 2302.20 | -18.51% | +0.00% | 507.78 | 20.892 | 59.06 | 62,447 | 26.85% |
| **Arena-Hard** | 64 | `orig_AV (v0.32)` | 2825.31 | +0.00% | +22.72% | 543.73 | 16.555 | 45.08 | 64,855 | 25.26% |
| **Arena-Hard** | 64 | `OUR_2D (g=1.5%)` | 2803.21 | -0.78% | +21.76% | **507.55 (-6.7%)** | 16.753 | **44.99** | 65,765 | 24.68% |
| **Mixed Short+Long** | 16 | `off (K=7)` | 923.60 | -4.54% | +0.00% | 499.31 | 14.219 | 41.36 | 58,842 | 28.05% |
| **Mixed Short+Long** | 16 | `orig_AV (v0.32)` | 967.54 | +0.00% | +4.76% | 484.79 | 13.579 | 36.11 | 64,442 | 24.33% |
| **Mixed Short+Long** | 16 | `OUR_2D (g=1.5%)` | 962.81 | -0.49% | +4.25% | **484.69** | 13.639 | 36.67 | 63,721 | 24.76% |

### 关键消融洞察（组件归因）
1. **`for_capture` 修复是长上下文提速的关键**：修完 `model_runner.py` 后，`attn_kv_high` 恢复真实 KV 读访存成本（`11.47 ms @ B=16`），`Long4K_v2` 相对 `orig_AV` 由 `-0.38%` 翻正至 **`+0.95%`**（较 `off` **`+10.67%`**）。
2. **`g=0` vs `g=1.5%` 精准拆出滞回门控的边界权衡**：
   - 在中并发 `c=16`，stale 置信度噪声占比大，`g=1.5%` 有效抑制过度裁剪，使 `OUR_2D` 从 `-1.15%`（`g=0`）跃升至 **`+1.88%`**（`2443.07 tok/s`，`TPOT=6.062 ms`、`ITL=22.20 ms` 均达最优）；
   - 在高并发 `c=64`，算力已高度饱和，`g=0` 纯解耦 2D 模型打出全场最高 **`4370.35 tok/s`**（相对 `orig_AV` **`+1.78%`**、相对 `off` **`+17.56%`**、`TPOT=12.627 ms`、`ITL=47.89 ms`），而全有/全无的 `g=1.5%` 会在部分边界步把裁剪退回满预算（448 tok）导致约 1.7% 回吐。
3. **单元测试**：`pytest -v test_decoupled_av_cost_model.py` **5/5 PASSED**（详见 `final_validation.log`）。
