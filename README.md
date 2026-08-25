# VLA Benchmark System

A general-purpose performance benchmarking tool for Vision-Language-Action (VLA) models. Given any checkpoint and a config file, it automatically produces a complete performance profile — no per-model scripting required.

## Goal

Provide a standardized, reusable benchmarking pipeline to support:
- Comparing deployment cost across model architectures during R&D
- Evaluating client-provided models with an objective, standardized methodology

## Quick Start

```bash
python vla_bench_system.py --config <your_config>.json
```

### Example Config

```json
{
  "model_name": "GR00T",
  "checkpoint_path": "/path/to/checkpoint",
  "module": "lerobot.policies.groot.modeling_groot",
  "class_name": "GrootPolicy",
  "task_text": "Right arm hands doll to left arm",
  "observation_spec": {
    "observation.state": {"shape": [1, 12]},
    "observation.images.top": {"shape": [1, 3, 480, 640]}
  },
  "sweeps": [
    {"n_action_steps": 20},
    {"n_action_steps": 40},
    {"n_action_steps": 80}
  ]
}
```

## Metrics

| Metric | Definition |
|---|---|
| TTFAC (Preprocessing) | Time to convert raw observation into model input tensors |
| Model Inference Latency | Forward-pass compute time |
| E2E Latency | TTFAC + Inference |
| **Pure Model Inference** | Action queue **forcibly cleared** before each call — measures the theoretical worst case |
| **Effective Control** | Queue allowed to run naturally — measures realistic deployed responsiveness |
| Generated Action Throughput | Horizon × Max Freq |
| Cold Start Time | Module import / checkpoint load / move-to-GPU, broken down separately |
| Param Breakdown | Parameter distribution across internal submodules |

**Pure vs. Effective is the most important design decision in this tool** — most VLA models maintain an internal action queue cache. Without separating these two modes, benchmark results become severely misleading (see the debugging journey below).

## Final Results (Four-Model Fair Comparison, Horizon=40)

| Model | Pure Latency | Pure Freq | Effective Latency | Effective Freq |
|---|---|---|---|---|
| ACT | 14.88 ms | 67.22 Hz | 1.59 ms | 627.96 Hz |
| π0 | 341.25 ms | 2.93 Hz | 11.17 ms | 89.53 Hz |
| GR00T | 151.56 ms | 6.60 Hz | 23.05 ms | 43.39 Hz |
| Diffusion Policy* | 496.61 ms | 2.01 Hz | 69.62 ms | 14.36 Hz |

*Diffusion Policy uses its training-time default Horizon=8

## Debugging Journey (the most valuable part of this project)

A complete record of "wrong hypothesis → colleague's challenge → direct verification → true root cause found":

1. Observed a "steep drop then plateau" latency curve for GR00T, initially attributed to an RTC compensation mechanism
2. Traced through the source code layer by layer, eventually locating and successfully modifying the `N1_7_NATIVE_ACTION_HORIZON` constant
3. **A colleague pointed out a contradiction in the data** → directly instrumented the code to check whether RTC was actually triggered → **found RTC was never triggered — the original hypothesis was entirely wrong**
4. Traced consecutive calls and found the real cause: **an internal action queue cache** (mixing cheap "cache-hit" calls with expensive "real inference" calls in the averaged statistics)
5. Fixed the tool to support both single-deque (`_action_queue`) and dict-of-deques (`_queues`) cache naming conventions

Full write-up in `docs/debugging_journey.md`.

## Repository Structure

```
vla_bench_system.py            — Main tool (latest version, dual-mode measurement)
configs/                          — Example configs per model
docs/
  metrics_definitions.md            — Full metric definitions
  debugging_journey.md                — Full debugging history (RTC hypothesis → queue cache discovery)
  final_results.md                      — Final four-model comparison
results/                                    — Per-model raw JSON results and charts
reports/                                      — Full technical documentation (docx)
```

## Methodology Takeaways

- Before benchmarking any model, check whether it has an internal action queue cache and what its attribute name is
- A standard deviation much larger than the mean is a strong signal of queue-cache contamination, not just noise
- Always report both Pure and Effective numbers when comparing models
- When results contradict theoretical expectations, verify via direct code instrumentation — not just statistical inference

## Related Repositories

- [dual-arm-vla-training](https://github.com/dododog122/dual-arm-vla-training) — the six models benchmarked here were trained in this project
