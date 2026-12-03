# Phase 0 报告 — Ryzen AI MAX+ 395（395-4）硬件实测

- 测量日期：2026-12-02 ～ 2026-12-03（UTC+8）
- 远程主机：`aup-SHC2-395-4`（`aup-NucBox-EVO-X2`），空闲（load 0.00）期间采集
- 正式数据以第二轮重跑 **`20261203-112038`** 为准；第一轮 `20261202-223954` 用于交叉验证
  （两轮偏差均 ≤ 2%）
- 原始输出：`out/`，完整性见 `phase0_manifest.sha256`
- 测量脚本：`cpu_triad.c`、`hip_microbench.cpp`、`run_phase0.sh` / `run_phase0b.sh`
  （远程副本 `~/phase0-395/`）；功耗采样分析：`analyze_sustained.py`
- 背景与硬件盘点详见 `README.md`

---

## 1. 设备事实（建模约束）

| 项目 | 实测值 |
|---|---|
| APU | AMD RYZEN AI MAX+ 395，16C/32T Zen5，max 5.19 GHz |
| iGPU | Radeon 8060S，**gfx1151**，**20 CU**（⚠️ 非营销标称 32 CU），2900 MHz，L2 2 MB |
| 统一内存 | 128 GiB LPDDR5X，256-bit，理论 ~256 GB/s；**CPU/iGPU 同一池** |
| iGPU 可见（GTT） | **117.19 GiB**（`amdgpu.gttsize=120000`，`totalGlobalMem` 同值） |
| ROCm | 10.1.0 |
| 推理栈 | Docker + `rocm/vllm:rocm10.1.0_..._vllm-0.29.0`，Qwen3-4B（SHA256 已验证） |

端侧建模三条硬约束：
1. **单一内存池**：GPU/CPU 共享同一 117.19 GiB，不可把两个池相加；
2. **无 PCIe 拷贝**：权重直接放 GTT，swap 是池内重分配，不是 D2H/H2D；
3. **功耗/热包络**：全载 socket ~82–90 W，必须用持续（sustained）速率而非峰值。

## 2. 内存带宽

| 路径 | GB/s（正式轮） | 交叉验证（第一轮） | 备注 |
|---|---|---|---|
| iGPU D2D kernel copy（4 GiB, best-of-10） | **209.8** | 210.0 | 理论 256 的 82% |
| iGPU D2D hipMemcpy（SDMA） | 209.4 | 209.4 | 与 kernel 持平 |
| H2D（1 GiB pageable） | 83.2 | 82.0 | 统一内存下的 CPU→iGPU 路径 |
| D2H（1 GiB pageable） | 69.0 | 69.6 | |
| CPU triad（1 线程） | 36.8 | 36.4 | |
| CPU triad（32 线程） | **106.9** | 106.7–107.0 | 理论的 42%，受功耗包络限制 |
| 持续 GEMM 时 DRAM 读（amd-smi 计数器） | 51.2 avg / 57.1 max | ~56.6 | 与 GEMM 访存需求自洽 |

**采用值：210 GB/s**（iGPU 侧 D2D，decode 权重读取路径）。
CPU 侧 ~107 GB/s 仅用于将来 CPU offload 建模，不入 DeviceSpec。

## 3. 算力（GEMM）

| n | FP16 best-of-10 | FP32 best-of-10 |
|---|---|---|
| 2048 | 38.4（L2 驻留，**不代表持续包络**） | 3.2 |
| 4096 | 31.3 | 3.2 |
| **8192** | **24.0** | 1.8 |
| 16384 | 15.7 | 1.1 |

持续 90 s FP16 GEMM（n=8192，DRAM 流式）：**23.21 TFLOPS**（1900 ops，0.0474 s/op），
90 s 内**无热衰减**。

**采用值：24 TFLOPS（FP16/bf16 名义值）**。理由：
- 4B 模型 prefill 为 compute-bound，decode 为 memory-bound，vLLM 默认 bf16 运行；
- n=8192 的 24.0（best）/ 23.2（持续）是诚实的 DRAM-bound 包络；n=2048 的 38.4 是
  L2 驻留小矩阵的虚高，不得入模；
- 24 相对持续值 23.2 留 ~3% 名义余量，与课程 9070XT 用标称值而非峰值的口径一致。

## 4. 延迟

| 指标 | 实测 |
|---|---|
| 小 kernel enqueue+exec | **3.9 µs**（20 000 次） |
| 小 GEMM（n=1024）sync-e2e | **716 µs/op**（1 000 次） |

3.9 µs 的 launch 开销对 decode 单 token 延迟（~36 ms @27.6 tok/s）可忽略；
但 batch=1 下每层 ~6 个 kernel 的 launch 累计仍 <1% step 时间，无需入模。

## 5. 持续负载功耗 / 热

90 s 满载 GEMM 期间 `amd-smi metric` 每 5 s 采样（n=18）：

| 指标 | min | avg | max |
|---|---|---|---|
| Socket 功率 (W) | 47.0 | **82.2** | **90.0** |
| GFX 功率 (W) | 15.0 | 29.3 | 36.6 |
| GFX 活动率 (%) | 50 | 95.2 | 100 |
| DRAM 读 (GB/s) | 18.5 | 51.2 | 57.1 |

结论：GFX 活动率维持 ~95–100% 且 90 s 无 TFLOPS 衰减 → **无热限频**；
但 socket 已到 82–90 W，接近包络上限，CPU 侧带宽只有 42% 理论值即源于此。
（本轮 `amd-smi metric` 输出不含时钟/温度字段，仅有活动率/功率/DRAM 计数器。）

## 6. CPU ‖ iGPU 争用

并发执行（CPU 32 线程 triad ‖ iGPU D2D 4 GiB）：

| 侧 | 单独 | 并发时 | 变化 |
|---|---|---|---|
| iGPU D2D | 209.8 GB/s | **210.1 GB/s** | **不变** |
| CPU triad 32t | 106.9 GB/s | 99.3 GB/s | **−7.1%** |

结论：短突发 iGPU 负载下 GPU 侧带宽完全不受 CPU 并发影响；CPU 侧损失 ~7%。
端侧推理（iGPU 满负荷 decode + CPU 做 detokenize/scheduler）的带宽冲突可忽略；
若将来建模 CPU offload 与 iGPU 推理长期并发，CPU 侧取 ~0.93 折扣即可。

## 7. 真实推理锚点（vLLM / Qwen3-4B）

- Docker vLLM（ROCm 0.29.1.dev0），batch=1，max-model-len 8192，bf16；
- **decode 27.56 tok/s**（256 tokens，wall 9.29 s）；
- 自洽性：bf16 权重 ~8.0 GB/token，÷ 210 GB/s ≈ 38 µs/token → 上限 ~26 tok/s，
  实测 27.6 在其 +6%（KV@256 tokens ≈ 47 MB 可忽略，部分权重 tile 被 L2 复用）。
  **与 §2 的 210 GB/s 带宽值闭环**。

## 8. 给模拟器 `DeviceSpec` 的填值建议（最终）

```
id:                  ryzen-ai-max-395
name:                Ryzen AI MAX+ 395 (gfx1151, 20 CU, unified LPDDR5X)
memory_bytes:        125829120000   # 117.19 GiB iGPU-visible GTT
compute_tflops:      24             # FP16/bf16 持续包络（23.2 持续 + 名义余量）
memory_bandwidth_gbps: 210          # iGPU D2D 实测
```

证据类别：`phase0_microbenchmark`（本机两轮实测 + vLLM 真实推理锚点）。
与课程 9070XT（`course_nominal`，厂商标称）不同，395 全部参数来自本机测量——
20 CU 与标称 32 CU 不符的事实要求必须以实测为准。

## 9. 遗留事项 / 下一步

1. **CPU 32 线程带宽 42% 理论值**：功耗包络所致；若将来做 CPU offload 建模需补
   单侧独占 + 功耗墙扫描（本轮未做，不影响 iGPU 侧 DeviceSpec）；
2. **Phase C**：395-4 上真实运行时剖析（vLLM step/显存占用采样，Qwen3-4B）；
3. **Phase D**：cost_calibration 建 device-scoped Profile（按 validation-protocol 留 holdout）；
4. **Phase E**：闭环验证 + 端侧部署报告（128 GiB 统一内存的容量优势：更大模型/更长
   上下文/更大 batch 研究）。
