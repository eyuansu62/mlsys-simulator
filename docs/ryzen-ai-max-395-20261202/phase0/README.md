# Phase 0 — Ryzen AI MAX+ 395 (395-4) 测量盘点

测量日期：2026-12-02（UTC+8），远程主机 `aup-SHC2-395-4`（`aup-NucBox-EVO-X2`）。
原始输出在 `out/`，哈希见 `phase0_manifest.sha256`。测量脚本：`cpu_triad.c`、
`hip_microbench.cpp`、`run_phase0.sh` / `run_phase0b.sh`（远程副本在
`~/phase0-395/`）。机器空闲（load 0.00，up 35 天）期间采集，采集期间无其他负载。

## 1. 硬件/软件事实

| 项目 | 值 | 来源 |
|---|---|---|
| APU | AMD RYZEN AI MAX+ 395，16C/32T Zen5，max 5.19 GHz | lscpu（inventory） |
| iGPU | Radeon 8060S，**gfx1151**（RDNA 3.5），PCI 1002:1586 | rocminfo / sysfs |
| iGPU CU 数 | **20**（HIP `multiProcessorCount=20`；amd-smi L2 cache 实例数 40 = 2/CU 交叉验证） | hip_microbench 输出 / amd_smi_static |
| iGPU 频率 | max 2900 MHz | amd-smi metric |
| iGPU L2 | 2 MB | HIP 属性 |
| 统一内存 | 128 GiB LPDDR5X（256-bit，OS 可见 124 GiB）；理论 ~256 GB/s | free / HIP 属性 |
| iGPU 可见内存（GTT） | **120000 MiB = 117.19 GiB**（`totalGlobalMem` 同值） | 内核参数 + HIP 属性 |
| 内核配置 | `amdgpu.gttsize=120000 ttm.pages_limit=30720000`（AMD《Trillion-Parameter LLM on an AMD Ryzen AI Max+ Cluster》一文推荐配置，BIOS iGPU carveout 保持 512 MB） | /proc/cmdline |
| 系统 | Ubuntu 24.04，kernel 7.0.0-38-generic | uname |
| ROCm | 10.1.0（amd-smi / rocminfo 可用，iGPU 被栈识别） | amd-smi version |
| PyTorch / vLLM / Docker | 均未安装（无 docker.sock） | 直接检查 |

⚠️ **CU 数与标称不符**：DMI 字符串为 "MAX+ 395 w/ Radeon 8060S"（营销 SKU 为 32 CU），
但本机实测 **20 CU**（两个独立来源一致）。设备模型必须以本机实测为准，不得套用 32 CU
理论峰值。

## 2. 内存带宽（实测）

| 路径 | GB/s | 备注 |
|---|---|---|
| iGPU D2D copy（计算 kernel，4 GiB，best-of-10） | **210.0** | 256 GB/s 理论值的 82% |
| iGPU D2D hipMemcpy（SDMA，4 GiB） | 209.4 | 与 kernel copy 持平 |
| H2D（1 GiB pageable，best-of-10） | 82.0 | 统一内存下的 CPU→iGPU 可见缓冲路径 |
| D2H（1 GiB pageable） | 69.6 | |
| CPU LPDDR5X triad（1 线程） | 36.4 | 2.4 GB 与 4.8 GB 工作集一致 |
| CPU LPDDR5X triad（32 线程） | **106.7–107.0** | 明显低于 256 GB/s 理论值 |
| 持续 GEMM 期间 DRAM 读（amd-smi 计数器） | ~56.6 | 与 GEMM 的访存需求自洽 |

CPU 侧 32 线程 triad 仅 ~107 GB/s（理论值的 42%）。iGPU 侧 210 GB/s 说明总线本身可达
更高带宽，CPU triad 的不足是核/内存控制器调度层面的（后续可复测 STREAM 原版或锁定
频率确认），不影响 iGPU 建模。

## 3. 算力（实测，hipBLAS/rocBLAS，square GEMM）

| 形状 | FP32 TFLOPS | FP16 TFLOPS |
|---|---|---|
| n=2048 | 3.21 | 40.1（L2 助推，2 MB L2 内） |
| n=4096 | 3.15 | 30.4 |
| n=8192 | 1.93 | 25.2 |
| n=16384 | 1.09 | 16.3 |
| **n=8192 持续 90 s** | — | **23.6（1933 ops，0.0466 s/op）** |

小矩阵 FP16 40 TFLOPS 是 L2 驻留效应，**不得**作为设备算力标称值。建模建议采用
大形状/持续值：FP16 ≈ 24–25 TFLOPS（持续 23.6），FP32 ≈ 3.2 TFLOPS（小形状）/
~1.9（大形状）。

## 4. 延迟与功耗

| 指标 | 值 |
|---|---|
| 微型 kernel 启动（20000 次，含 exec） | 3.38 µs/launch |
| 1024³ GEMM + 每次 stream sync（1000 次） | 716 µs/op |
| 空闲 socket / 系统功耗 | 12 W / 63 W，iGPU 38 °C |
| 持续 FP16 GEMM：socket 功耗 | avg 82.7 W，max 90 W（18 个 5 s 采样） |
| 持续：GFX 功耗 / 活动度 | avg 28.7 W（max 38 W）/ avg 95.7%（max 100%） |

持续负载下 socket 峰值 90 W，未见 <90 W 的硬性功耗墙（APU power limit 未暴露于
amd-smi，N/A）；90 s 内 TFLOPS 无衰减（23.6 vs 同形状 burst 25.2，94%）。

## 5. CPU / iGPU 并发争用（单次证据，best-of-N 口径）

CPU triad 32 线程 与 iGPU D2D copy 同时运行：

| 负载 | 单独 | 并发 | 变化 |
|---|---|---|---|
| CPU triad 32t | 107.0 GB/s | 103.7 GB/s | −3.1% |
| iGPU D2D | 210.0 GB/s | 210.2 GB/s | ≈0% |

方向性结论：iGPU 大流量访问基本不受并发 CPU 负载影响，受损的是 CPU 侧。注意这是
best-of-N 口径的单次测量，Phase D/E 需要更严格的争用协议。

## 6. 给 Phase B（设备定义）的参数建议

```
id:        ryzen-ai-max-395
name:      Ryzen AI MAX+ 395 (gfx1151, 20 CU)
memory_bytes:  125829120000        # iGPU GTT 可见 = 117.19 GiB（120 GiB 统一内存，BIOS carveout 512 MiB）
memory_bandwidth_gbps: 210        # iGPU D2D 实测（82% of 256 GB/s 理论）
compute_tflops: 24                # FP16 持续（BF16/FP16 权重推理口径）
```

配套建模决策（详见计划）：
- 统一内存单一池语义；"swap" 无 PCIe 拷贝成本，`swap_d2h/h2d` 语义改为主池内重分配；
- CPU 侧有效带宽 107 GB/s 供 CPU 相关路径（tokenize/采样/host buffer）参考；
- 持续功耗 82.7 W（90 s GEMM），90 s 无性能衰减，v1 不需要功耗墙模型；
- NPU（XDNA）不建模。

## 7. 遗留问题（Phase C 前置）

1. **Docker 未安装**：用户计划用 docker 里的 vLLM；本机无 docker.sock，且 `aup` 用户
   无免密 sudo。需要用户安装 Docker（或提供容器运行时方式）。
2. vLLM × ROCm 10.1 × gfx1151 的 wheel 兼容性未验证（Phase C 的 go/no-go）。
3. CPU triad 偏低的原因未定位（可锁频复测）；不影响 iGPU 建模，但影响 CPU 侧路径
   参数可信度。
4. 争用数据为单次 best-of-N 口径，Phase D/E 需要协议化的重复测量。
5. 20 CU 与 32 CU 标称的差异：建议向机器提供方确认 SKU（工程样品/降频 bin），
   设备模型以本机实测为准。
