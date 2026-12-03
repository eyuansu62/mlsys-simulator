# Phase 1 报告 — 395-4 vLLM 真实运行时剖析（Phase C）

- 日期：2026-12-03（UTC+8），主机 `aup-SHC2-395-4`
- 栈：Docker + `rocm/vllm`（vLLM 0.29.1.dev0，ROCm 10.1），Qwen3-4B（bf16，
  SHA256 已验证），`--max-model-len 8192`，默认 `gpu_memory_utilization=0.9`
- 方法：OpenAI 兼容流式 API（`stream=true` + `ignore_eos` 强制定长生成 + usage），
  逐 token 时间戳；并发 = 同时发射 N 个请求（vLLM 连续批处理）
- 脚本：`phase_c_profile.py`（剖析）、`phase_c_monitor.sh`（2s 粒度 amd-smi + GTT）、
  `run_phase1.sh`（编排）、`analyze_phase_c.py`（汇总）
- 原始数据：`out/results_20261203-113522.json`、`out/monitor_20261203-113522.tsv`、
  `out/run_*.stderr`

## A. TTFT × prompt 长度（prefill，C=1）

| 实际 prompt tokens | TTFT (s) | 有效 prefill 速率 |
|---|---|---|
| 191 | 0.105 | — |
| 799 | 0.181 | ~6.1k tok/s（小 prompt 路径差异） |
| 3231 | 0.891 | ~3.8k tok/s |
| 6461 | 1.561 | ~4.3k tok/s |

**采用值：prefill ≈ 3500–4500 tok/s，固定开销 ~50–60 ms。**
FLOPs 自洽：4.3k tok/s × 有效 ~1.6×4 GFLOP/tok（短上下文 attention 占比小）
≈ 22–28 TFLOPS，落在 Phase 0 持续 GEMM 包络（23.2）附近。
prefill:decode ≈ 150:1 —— 对 decode 主导的负载，TTFT 不是瓶颈。

## B. decode TPOT × 并发（核心校准数据）

prompt~512（实际 ~800+ tokens），每请求强制 128 tokens，C = 1/2/4/8/16/32：

| C | 聚合吞吐 (tok/s) | 每请求 TPOT 均值 | p99 | 每请求 (tok/s) |
|---|---|---|---|---|
| 1 | **26.9** | 36.9 ms | 40.9 ms | 26.94 |
| 2 | 52.4（1.95×） | 37.0 ms | 38.8 ms | 26.52 |
| 4 | 104.7（3.9×） | 37.4 ms | 38.3 ms | 26.23 |
| 8 | 186.6（6.9×） | 41.9 ms（+11%） | 43.6 ms | 23.36 |
| 16 | 343.7（12.8×） | 44.9 ms（+22%） | 92.6 ms | 21.61 |
| 32 | **580.6（21.6×）** | 52.5 ms（+42%） | 97.3 ms | 18.20 |

**关键结论**：
1. C=1 的 26.9 tok/s 与 Phase 0 锚点 27.56 tok/s、以及 210 GB/s 带宽模型
   （8 GB 权重 ÷ 36.9 ms ≈ **217 GB/s 有效读带宽**）三方闭环；
2. **C≤4 近完美线性扩展**（TPOT 恒定 ~37 ms），C=32 时聚合吞吐 21.6×（理想 32× 的
   68%），**32 并发仍未见硬墙**；
3. 扩展性损失可用带宽预算完整解释：每 step 读 = 权重 8 GB + KV（随 C 线性增长，
   Qwen3-4B 144 KB/tok）。C=32 时 ≈ 8 + 4.2 GB ≈ 12.2 GB/step ÷ 210 GB/s ≈ 58 ms，
   实测 TPOT 52.5 ms（+11%，L2 复用）——**decode 扩展由统一内存带宽决定，不是算力**；
4. C≥16 出现 p99 尾部（~93–97 ms，均值 2×）：批内调度/抢占尾部，校准时应保留 p99。

## C. 功耗 / 热

运行全程（n=18，2s 粒度）：socket 均值 70.3 W / 峰值 92 W；GFX 均值 19.6 W /
峰值 27.2 W；GFX 活动率均值 87% / 峰值 100%。
对比 Phase 0 持续 GEMM（socket 82 W / GFX 29 W）：**decode 功耗显著低于纯 GEMM**
（memory-bound，CU 算力未饱和）。端侧持续 decode 的服务功耗包络 ≈ **70–90 W**。

## D. 内存占用（GTT / KV 预算）

- GTT 占用全程恒定 **108.1 GiB**（vLLM 0.9 预分配，117.19 GiB 可见的 92%）；
- KV 可用 ≈ 108.1 − ~8（权重）− 激活/碎片 ≈ **~95 GiB**：
  按 144 KB/tok，满 8192 上下文每请求 ≈ 1.15 GiB → **~80 并发满上下文请求**；
  短上下文（~1K tok）可达 ~700+ 并发序列。
- 端侧 128 GiB 统一内存的核心优势在此：**同规格独显（16 GiB）放不下 KV，
  而这台机器可以跑满上下文 × 80 并发**。

## E. 重要 caveat（仪表选择）

`amd-smi metric` 的 `APU_AVERAGE_DRAM_READS` 计数器在本次运行中峰值仅 ~58 GB/s，
与带宽模型要求的 ~210 GB/s 及 Phase 0 hip D2D 实测（209.8 GB/s）矛盾——
**该计数器未捕获 iGPU 完整 DRAM 流量**（可能为 CPU 侧/长窗口平均）。
后续所有带宽结论以 **hip 直测 + 吞吐反推** 为准，不用此计数器。
（Phase 0 持续 GEMM 时该计数器 ~51–57 GB/s，同量级偏低，佐证。）

## F. 给 Phase D 校准的输入（device-scoped Profile）

| 参数 | 值 | 证据 |
|---|---|---|
| decode @ C=1 | 26.9 tok/s，TPOT 36.9 ms（p99 40.9） | 本轮 + Phase 0 锚点闭环 |
| 聚合吞吐–C 曲线 | 26.9 → 580.6 tok/s（C=1→32），68% 理想线性 | 本轮 |
| TPOT–C 曲线 | 36.9 → 52.5 ms，p99 尾部 C≥16 | 本轮 |
| prefill | 3500–4500 tok/s + 50–60 ms 开销 | 本轮 |
| 带宽模型 | step 时间 = (8 GB 权重 + 144 KB/tok×KV) ÷ ~210 GB/s | 本轮 B3 交叉验证 |
| KV 预算 | ~95 GiB（~80 × 满 8K 并发） | 本轮 D |
| 服务功耗 | 70–90 W socket | 本轮 C |

## G. 产出清单

`phase_c_profile.py` / `phase_c_monitor.sh` / `run_phase1.sh` / `analyze_phase_c.py` /
`phase1_report.md` / `out/`（results + monitor + run stderr/stdout）。
远端副本：395-4 `~/phase1-395/`、`~/phase_c_*.py`、`~/run_phase1.sh`。
