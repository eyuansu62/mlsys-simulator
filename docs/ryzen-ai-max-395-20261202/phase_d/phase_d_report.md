# Phase D 报告 — 395 完整成本校准（step-wall 采集 + whole-step 拟合）

- 日期：2026-12-03。采集在 395-4 的 rocm/vllm 容器内（Qwen3-4B @ vLLM 0.29.1.dev0，gfx1151/20 CU）；
  数据集构建、拟合、验证全部本地复现（无需硬件）。
- 目标：闭合 Phase E 找到的 **prefill 缺口**（短 prefill 缺固定开销项、长 prefill 被
  `compute_tflops=24`（n=8192 持续 GEMM）标量压低），产出一个 **395 作用域的校准工件**
  （freeze / fit / validate，rep3 留出）。
- 方法：选 **whole-step 非负仿射拟合**（`whole_step_nonnegative_affine_session_medians_v1`）——
  只需 `step_wall`（整步 wall time）记录，**不需要** 9070 那套独立的 profiler 组件（GEMM/Attention）采集。

## 1. 采集：step-hook 拿干净的 per-step wall time + shape

vLLM 0.29 的关键坑（都踩过并解决）：

| 坑 | 现象 | 解法 |
|---|---|---|
| EngineCore 默认进程外（MPClient） | 主进程 monkey-patch 不触发 | `VLLM_ENABLE_V1_MULTIPROCESSING=0`（in-process）|
| `get_output` 调的是 init 时绑定的 `step_fn` | patch 类方法 `EngineCore.step` 无效 | 创建 LLM 后**直接 wrap `core_obj.step_fn`** |
| `async_scheduling` 自动开启 → `max_concurrent_batches=2` | `step_fn=step_with_batch_queue`，per-step wall time 被"只提交不等待"的 step 污染 | wrap **同步 `EngineCore.step`**（schedule→execute→`future.result()`→sample→update，无 batch queue）|
| `enable_prefix_caching=True` + 重复相同 prompt | 100 个 prefill 样本里第 2 个起命中前缀缓存，`num_scheduled≠[S]`，**prefill 全丢** | `enable_prefix_caching=False`（每个 prefill 都是全新完整计算）|

hook 落点：`Scheduler.schedule`（经 `AsyncScheduler` 子类继承生效）抓 `num_scheduled_tokens`→shape；
`core_obj.step_fn`（同步 step）外裹 `perf_counter + torch.cuda.synchronize()`→wall time。

**grid**：prefill S=128/512/2048（B=1，max_tokens=1，100 样本）；decode B=1/4/16 C=1024
（max_tokens=128 → 每次 127 个 decode 样本）；会话 rep1/rep2/rep3。context 约定对齐
`import_cost_trace.reconstruct_contexts`：prefill=`[0]`，decode 第 p 步=`C+p`。
采集配置：`max_num_batched_tokens=16384, max_num_seqs=64, gpu_memory_utilization=0.9,
enforce_eager=False（FULL_AND_PIECEWISE CUDA graph）, dtype=bfloat16, enable_prefix_caching=False`。

**结果**：2043 条观测（prefill 900 + decode 1143）。step time 极稳（decode B=1 rep1/2/3
= 37.70/37.70/37.70 ms；B=16 = 56.86/56.91/56.93 ms），无 batch-queue 污染。

## 2. 数据集 + 留出

`analytical_cost_dataset_v1`，2043 条 `step_wall` 记录，每条含 `nominal_cost_features`
（395 DeviceSpec + Qwen3-4B 的 nominal 宏：nonattention/attention/layers）与 395 运行域
（identity / execution_mode=`graph_full_and_piecewise_configured` / attention_backend=`ROCM_ATTN` /
timing_boundary=`ryzen395_step_hook_wall_v1`）。**2 个 domain**（prefill、decode）。

回顾性 group-留出（对齐 9070 协议，rep3 与拟合在**会话**和**形状**上都分离）：

| 角色 | 会话 × 形状 | 条数 |
|---|---|---|
| training | rep1+2 × ENDPOINTS（prefill S=128/2048，decode B=1/16）| 908 |
| holdout | rep3 × MIDDLES（prefill S=512，decode B=4）| 227 |
| repeat | rep3 × ENDPOINTS | 454 |
| unused | rep1+2 × MIDDLES | 454 |

## 3. 拟合（whole-step 非负仿射，`observed ≈ scale·nominal + intercept`）

| phase | scale | intercept | 约束 | 说明 |
|---|---|---|---|---|
| **prefill** | 0.9332 | 23.75 ms | 未触发（unconstrained）| 短 prefill S=128 实测 1.40–1.54×nominal（固定开销），长 S=2048 ≈0.96×nominal；仿射干净地把两者分开 |
| **decode** | 1.0614 | 0 | 触发（intercept 钳到 0）| B=1 实测 0.964×nominal（比 nominal 快），B=16 实测 1.118×nominal（比 nominal 慢——每请求独立 KV，无前缀缓存共享）；过原点仿折是折中 |

稳定性门（freeze 前置）：≥2 会话/形状、≥2 形状、会话中位比 ≤1.25 —— 全过（数据极稳）。

## 4. 验证（rep3 留出，不改任何拟合参数）

**判定：PASS**

| 分区 | cell_mape | 逐 cell（observed / predicted / rel_err）|
|---|---|---|
| holdout | 11.0% | S=512：159.7 / 179.9 / 12.7%；B=4：40.3 / 44.0 / 9.2% |
| repeat | 5.5% | S=128：68.8 / 65.1 / 5.5%；S=2048：681.8 / 674.2 / 1.1%；B=1：37.7 / 41.5 / 10.1%；B=16：56.9 / 54.0 / 5.2% |

（接受阈 30% 相对误差；所有 cell 都在阈值内。）

## 5. 校准后预测 vs 基线 vs 实测（6 shape）

| shape | nominal | default(0.5) | **calib** | measured | cal/meas | nom/meas |
|---|---|---|---|---|---|---|
| S=128 | 44.27 | 88.91 | 65.06 | 67.91 | **0.958** | 0.652 |
| S=512 | 167.39 | 335.14 | 179.95 | 159.02 | 1.132 | 1.053 |
| S=2048 | 697.08 | 1394.52 | 674.24 | 680.36 | **0.991** | 1.025 |
| B=1 | 39.05 | 78.46 | 41.44 | 37.70 | 1.099 | 1.036 |
| B=4 | 41.26 | 82.90 | 43.80 | 40.24 | 1.088 | 1.025 |
| B=16 | 50.13 | 100.64 | 53.21 | 56.89 | 0.935 | 0.881 |

**mean |pred/meas − 1|：calibrated = 7.2% ＜ nominal = 10.1% ＜ default = 89.6%。**

## 6. 核心判断

1. **Phase D 校准是 395 的最佳解析预测器**（7.2% MAPE），显著优于 nominal（10.1%）与
   9070 口径的 default（89.6%，~2× 偏差，完全不迁移——再次确认 default 校准不能套端侧 iGPU）。
2. **prefill 缺口闭合**：短 prefill（S=128）nominal 缺固定开销项、比实测快 65%（nom/meas=0.652）；
   校准的 23.75 ms intercept 补上后降到 0.958（差 4%）。长 prefill（S=2048）校准 0.991，几乎完美。
   即"24 TFLOPS 持续标量对 prefill 偏保守"这个问题**交给校准解决**，**不动设备标量**（Phase E 的建议）。
3. **decode 在 ~10% 内**：校准后 B=1/4/16 都在 5–10% 内。残留结构：B=1 比 nominal 快、B=16 比
   nominal 慢（每请求独立 KV、无跨请求共享），单一仿折只能折中；如需更细可按 batch 分段。
4. **端侧优势被完整表达**：117.19 GiB 统一内存 + 210 GB/s，decode 聚合随 batch 线性扩展、无显存墙，
   校准在留出会话（rep3）上验证通过——校准**没有过拟合训练会话**。

## 7. 产物与复现

- `collect_stepwall.py`（容器内采集）→ `phase_d_stepwall.json`（2043 观测 + run_context）。
- `build_and_fit.py` → `out/{dataset,split,fit_spec,fit,validation}.json`。
- `compare_calibration.py` → `out/compare_results.json`。
- 复现（本地，无硬件）：
  `PYTHONPATH=<repo> python3 docs/ryzen-ai-max-395-20261202/phase_d/build_and_fit.py`
  与 `.../compare_calibration.py`（读 `phase_d_stepwall.json` + `out/fit.json`）。
- 采集复现（需 395 + 停 server）：`docker run ... python collect_stepwall.py`（server 已恢复）。
