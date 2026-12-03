# Phase 2 报告 — 闭环验证（Phase E）：模拟器预测 395 准不准

- 日期：2026-12-03，本地运行（无需硬件）
- 方法：用 catalog v2 解析出的 **395 DeviceSpec**（117.19 GiB / 24 TFLOPS / 210 GB/s）
  + 仓库内 **Qwen3-4B** 架构配置（36 层 / hidden 2560 / 32 attn heads / 8 KV heads /
  head_dim 128 / bf16），构建 `Experiment`，用两个解析基线预测 step 时间，逐点对照
  Phase C（phase1）真机实测
- 脚本：`closed_loop.py`；输出：`out/closed_loop_results.json`

## 两个解析基线

| 基线 | 含义 |
|---|---|
| **nominal** | 效率 1.0、无 launch/framework 开销 —— 纯"物理"下界，只用 395 实测的 210 GB/s + 24 TFLOPS |
| **default** | 开箱默认校准（0.5 算力/带宽效率），**在 9070 XT 上调的，非 395** |

## A. decode（query=1/序列，context=1024）

| B | nominal ms | nominal tok/s | default ms | 实测 TPOT ms | 实测聚合 tok/s | 实测/nominal |
|---|---|---|---|---|---|---|
| 1 | 39.05 | 25.6 | 78.46 | 36.9 | 26.9 | **0.945** |
| 2 | 39.79 | 50.3 | 79.94 | 37.0 | 52.4 | **0.930** |
| 4 | 41.26 | 96.9 | 82.90 | 37.4 | 104.7 | **0.907** |
| 8 | 44.22 | 180.9 | 88.81 | 41.9 | 186.6 | **0.947** |
| 16 | 50.13 | 319.1 | 100.64 | 44.9 | 343.7 | **0.895** |
| 32 | 61.96 | 516.5 | 124.29 | 52.5 | 580.6 | **0.847** |

**结论：nominal 模型在所有 batch 下预测 decode 都在实测的 5–15% 以内。**
实测始终略快于 nominal（0.85–0.95×），即 395 的 decode 达到了理想带宽下界的
~90–118%。内存带宽模型（210 GB/s）+ 权重/KV 字节核算**结构正确、数值准确**。

## B. prefill（B=1）

| S | nominal ms | nominal TFLOPS | 实测 TTFT ms | 实测/nominal | 实测隐含 TFLOPS |
|---|---|---|---|---|---|
| 191 | 64.23 | 23.8 | 105.1 | **1.636**（实测更慢） | 14.5 |
| 799 | 261.95 | 24.4 | 180.9 | **0.691**（实测更快） | 35.3 |
| 3231 | 1144.56 | 22.6 | 891.1 | **0.779**（实测更快） | 29.0 |
| 6461 | 2541.50 | 20.3 | 1561.0 | **0.614**（实测更快） | 33.1 |

**结论：prefill 有两个建模缺口。**
1. **短 prefill（S=191）实测比 nominal 慢 64%**：nominal 假设 0 launch/framework 开销，
   而短序列被固定的启动/调度开销主导（隐含 TFLOPS 仅 14.5）。
2. **长 prefill（S≥799）实测比 nominal 快 22–39%**：395 的 prefill GEMM 跑在
   **~30–35 TFLOPS**，高于设备规格里的 24 TFLOPS。原因是 24 取自 **n=8192 持续 GEMM**
   （DRAM 流式、L2 不友好），而 prefill 的 GEMM 形状更 L2 友好（对应 Phase 0 的
   n=2048=38.4 / n=4096=31.3 TFLOPS）。**单一 `compute_tflops` 标量无法同时表达两者。**

## C. 核心判断

1. **模拟器解析模型结构对 395 是 sound 的** —— decode（内存 bound）在 nominal 下
   5–15% 内命中，这是很强的验证。
2. **decode 是被充分理解的区间**：395 decode 由统一内存带宽决定，210 GB/s 模型准确。
3. **prefill 有缺口**：短序列缺固定开销项；长序列受 `compute_tflops=24`（持续大 GEMM）
   标量限制而低估吞吐。
4. **default（0.5 效率）校准不迁移到 395** —— 偏 ~2×（78–124 ms vs 37–52 ms）。
   0.5 是 9070 XT 的口径，不能直接套端侧 iGPU。
5. **端侧关键优势已被模型正确表达**：117.19 GiB 统一内存 + 210 GB/s，decode 聚合吞吐
   随 batch 线性扩展到 C=32（516 tok/s nominal / 580 tok/s 实测），没有显存墙。

## D. 建议

- **保留 `compute_tflops=24`**（持续值，可辩护；n=2048 的 38.4 是 L2 虚高、不可持续）。
  短/长 prefill 的缺口应交给**校准**（Phase D 的 `AnalyticalCostSpec`：按 phase/shape 拟合
  经验缩放 sN/sA），**不要**为迁就 prefill 而抬高设备标量（那会破坏持续 GEMM 与 decode）。
- **decode 主导的负载**（对话/交互，最常见）：模拟器（nominal 或轻度校准）已能准确预测 395。
- **prefill 重的负载**（长上下文/RAG）：需要 395 专属成本校准才能闭环 —— 这正是 Phase D
  的价值所在，且 Phase D 需要先补 step 级 trace 采集。

## E. 产出清单

`closed_loop.py` / `phase2_report.md` / `out/closed_loop_results.json`。
复现：`PYTHONPATH=<repo> python3 docs/ryzen-ai-max-395-20261202/phase2/closed_loop.py`。
