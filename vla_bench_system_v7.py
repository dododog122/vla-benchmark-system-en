"""
VLA 通用效能檢測系統 v7（最終版）
================================
關鍵修正：
  - 佇列偵測支援兩種命名模式：
    (1) 單一佇列：_action_queue / action_queue / _queue（如 GR00T）
    (2) 字典型佇列：_queues（如 Diffusion Policy，內含 observation.state /
        action / observation.images 三個獨立 deque，需清空 "action" 這個 key）
  - 先前版本（v5/v6）僅檢查單一佇列命名，導致 Diffusion Policy 被誤判為
    「無佇列機制」，實際上其 pure_inference 測量混雜了查表與真實推論樣本，
    產生標準差遠大於平均值（167ms std vs 62-72ms mean）的失真結果。
  - 修正後兩種模式皆能正確清空，確保 pure_inference 100% 為真實推論樣本。
"""

import argparse
import time
import json
import subprocess
import platform
import torch
import importlib
from datetime import datetime


# ============================================================
# 硬體資訊
# ============================================================
def get_hardware_info():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True
        )
        gpu_line = result.stdout.strip().split(",")
        return {
            "gpu_name": gpu_line[0].strip(),
            "gpu_memory": gpu_line[1].strip(),
            "driver_version": gpu_line[2].strip() if len(gpu_line) > 2 else "unknown",
            "platform": platform.platform(),
        }
    except Exception:
        return {"gpu_name": "unknown", "gpu_memory": "unknown", "platform": platform.platform()}


# ============================================================
# 模型載入 + 冷啟動時間
# ============================================================
def load_policy_with_cold_start(module_path, class_name, checkpoint_path, config_overrides=None):
    cold_start = {}
    t0 = time.time()
    module = importlib.import_module(module_path)
    PolicyClass = getattr(module, class_name)
    t1 = time.time()
    cold_start["module_import_s"] = t1 - t0

    policy = PolicyClass.from_pretrained(checkpoint_path)
    t2 = time.time()
    cold_start["checkpoint_load_s"] = t2 - t1

    if config_overrides:
        for k, v in config_overrides.items():
            if hasattr(policy.config, k):
                setattr(policy.config, k, v)

    policy.eval()
    policy.to("cuda")
    torch.cuda.synchronize()
    t3 = time.time()
    cold_start["move_to_gpu_s"] = t3 - t2
    cold_start["total_cold_start_s"] = t3 - t0

    return policy, cold_start


# ============================================================
# 佇列偵測與清空（v7 修正版：同時支援單一與字典型佇列）
# ============================================================
def find_queue_info(policy):
    """
    回傳 (kind, attr_name) 或 None：
      kind="single" → policy.<attr_name> 本身是一個 deque/list
      kind="dict"   → policy.<attr_name> 是一個 dict，內含多個 deque，
                      需逐一清空所有 value
    """
    for attr_name in ("_action_queue", "action_queue", "_queue"):
        if hasattr(policy, attr_name):
            queue = getattr(policy, attr_name)
            if queue is not None and hasattr(queue, "clear"):
                return ("single", attr_name)

    if hasattr(policy, "_queues"):
        queues_dict = getattr(policy, "_queues")
        if isinstance(queues_dict, dict) and len(queues_dict) > 0:
            return ("dict", "_queues")

    return None


def clear_action_queue(policy, queue_info):
    if queue_info is None:
        return False
    kind, attr_name = queue_info
    if kind == "single":
        getattr(policy, attr_name).clear()
        return True
    elif kind == "dict":
        queues_dict = getattr(policy, attr_name)
        for key, q in queues_dict.items():
            if hasattr(q, "clear"):
                q.clear()
        return True
    return False


def get_param_breakdown(policy, max_depth=2):
    def walk(module, depth):
        children = list(module.named_children())
        if not children or depth >= max_depth:
            return None
        breakdown = {}
        for name, child in children:
            n_params = sum(p.numel() for p in child.parameters())
            if n_params > 0:
                breakdown[name] = n_params
        return breakdown

    top_level = walk(policy, 0)
    if not top_level:
        total = sum(p.numel() for p in policy.parameters())
        return {"note": "無法拆解子模組", "total_params": total}

    total_params = sum(p.numel() for p in policy.parameters())
    if len(top_level) <= 2:
        for name, n in list(top_level.items()):
            if n / total_params > 0.9:
                sub_module = dict(policy.named_children())[name]
                deeper = walk(sub_module, 0)
                if deeper and len(deeper) > 1:
                    return {"note": f"拆解自 {name} 內部", "breakdown_m_params": {k: v / 1e6 for k, v in deeper.items()}}

    return {"note": "頂層子模組拆解", "breakdown_m_params": {k: v / 1e6 for k, v in top_level.items()}}


def build_dummy_obs(obs_spec, task_text=None):
    obs = {}
    for key, spec in obs_spec.items():
        obs[key] = torch.randn(*spec["shape"])
    if task_text:
        obs["task"] = [task_text]
    return obs


# ============================================================
# 模式 A：Pure Model Inference（強制清空佇列，每次都真正推論）
# ============================================================
def measure_pure_inference(policy, preprocessor, dummy_obs, queue_info, warmup=15, trials=50):
    ttfac_list, inference_list = [], []
    for i in range(warmup + trials):
        clear_action_queue(policy, queue_info)
        torch.cuda.synchronize()
        s1 = time.time()
        processed = preprocessor(dummy_obs)
        torch.cuda.synchronize()
        s2 = time.time()
        with torch.no_grad():
            action = policy.select_action(processed)
        torch.cuda.synchronize()
        s3 = time.time()
        if i >= warmup:
            ttfac_list.append((s2 - s1) * 1000)
            inference_list.append((s3 - s2) * 1000)

    avg_ttfac = sum(ttfac_list) / len(ttfac_list)
    avg_inference = sum(inference_list) / len(inference_list)
    std_inference = (sum((x - avg_inference) ** 2 for x in inference_list) / len(inference_list)) ** 0.5

    return {
        "ttfac_ms": avg_ttfac,
        "inference_latency_ms": avg_inference,
        "inference_latency_std_ms": std_inference,
        "e2e_latency_ms": avg_ttfac + avg_inference,
        "raw_samples_ms": inference_list,  # 保留原始樣本，方便事後檢查是否仍有異常
    }


# ============================================================
# 模式 B：Effective Control（保留佇列自然運作）
# ============================================================
def measure_effective_control(policy, preprocessor, dummy_obs, horizon, warmup=15, trials=None):
    """
    trials 若未指定，自動設為至少涵蓋 3 個完整佇列循環的樣本數
    （3 x horizon），確保平均值不會因樣本數不足而失真。
    """
    if trials is None:
        trials = max(50, horizon * 3)

    ttfac_list, inference_list = [], []
    for i in range(warmup + trials):
        torch.cuda.synchronize()
        s1 = time.time()
        processed = preprocessor(dummy_obs)
        torch.cuda.synchronize()
        s2 = time.time()
        with torch.no_grad():
            action = policy.select_action(processed)
        torch.cuda.synchronize()
        s3 = time.time()
        if i >= warmup:
            ttfac_list.append((s2 - s1) * 1000)
            inference_list.append((s3 - s2) * 1000)

    avg_ttfac = sum(ttfac_list) / len(ttfac_list)
    avg_inference_overall = sum(inference_list) / len(inference_list)

    return {
        "ttfac_ms": avg_ttfac,
        "inference_latency_ms": avg_inference_overall,
        "e2e_latency_ms": avg_ttfac + avg_inference_overall,
        "n_samples": len(inference_list),
    }


def measure_power_and_memory(fn):
    power_log = "/tmp/vla_bench_power.csv"
    proc = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv", "-l", "1"],
        stdout=open(power_log, "w")
    )
    time.sleep(0.5)
    result = fn()
    time.sleep(0.5)
    proc.terminate()

    with open(power_log) as f:
        lines = f.readlines()[1:]
    powers, mems = [], []
    for l in lines:
        parts = l.strip().split(",")
        if len(parts) == 2:
            try:
                powers.append(float(parts[0].replace(" W", "")))
                mems.append(float(parts[1].replace(" MiB", "")))
            except Exception:
                pass

    stats = {
        "power_avg_w": sum(powers) / len(powers) if powers else None,
        "power_max_w": max(powers) if powers else None,
        "gpu_mem_avg_mib": sum(mems) / len(mems) if mems else None,
        "gpu_mem_max_mib": max(mems) if mems else None,
    }
    return result, stats


def resolve_horizon(model_cfg, sweep_overrides):
    if sweep_overrides:
        for key in ("n_action_steps", "chunk_size", "horizon"):
            if key in sweep_overrides:
                return sweep_overrides[key]
    for key in ("n_action_steps", "chunk_size", "horizon"):
        if key in model_cfg:
            return model_cfg[key]
    return 1


# ============================================================
# 單一設定的完整測試
# ============================================================
def run_single_config(model_cfg, sweep_overrides=None):
    policy, cold_start = load_policy_with_cold_start(
        model_cfg["module"], model_cfg["class_name"], model_cfg["checkpoint_path"],
        config_overrides=sweep_overrides
    )

    queue_info = find_queue_info(policy)
    has_queue = queue_info is not None
    param_breakdown = get_param_breakdown(policy)

    from lerobot.policies.factory import make_pre_post_processors
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=model_cfg["checkpoint_path"]
    )

    dummy_obs = build_dummy_obs(model_cfg["observation_spec"], model_cfg.get("task_text"))
    warmup = model_cfg.get("warmup", 15)
    trials = model_cfg.get("trials", 50)
    horizon = resolve_horizon(model_cfg, sweep_overrides)

    # ---- 模式 A：Pure Model Inference ----
    def run_pure():
        return measure_pure_inference(policy, preprocessor, dummy_obs, queue_info, warmup, trials)
    pure_result, pure_power = measure_power_and_memory(run_pure)

    # 診斷：若標準差仍異常大，主動警告使用者
    if pure_result["inference_latency_std_ms"] > pure_result["inference_latency_ms"]:
        print(f"警告：{model_cfg['model_name']} 的 pure_inference 標準差"
              f"（{pure_result['inference_latency_std_ms']:.2f}ms）大於平均值"
              f"（{pure_result['inference_latency_ms']:.2f}ms），"
              f"可能仍有未被正確清空的快取機制，建議檢查 raw_samples_ms 逐筆確認")

    # ---- 模式 B：Effective Control ----
    if has_queue:
        def run_effective():
            return measure_effective_control(policy, preprocessor, dummy_obs, horizon, warmup)
        effective_result, effective_power = measure_power_and_memory(run_effective)
    else:
        effective_result = {k: v for k, v in pure_result.items() if k != "raw_samples_ms"}
        effective_power = dict(pure_power)

    model_size_b = sum(p.numel() for p in policy.parameters()) / 1e9

    pure_freq = 1000 / pure_result["e2e_latency_ms"]
    effective_freq = 1000 / effective_result["e2e_latency_ms"]

    result = {
        "has_queue_mechanism": has_queue,
        "queue_info": str(queue_info),

        "pure_inference": {
            **{k: v for k, v in pure_result.items() if k != "raw_samples_ms"},
            "max_freq_hz": pure_freq,
            "generated_action_throughput": horizon * pure_freq,
            **pure_power,
        },
        "effective_control": {
            **effective_result,
            "max_freq_hz": effective_freq,
            "generated_action_throughput": horizon * effective_freq,
            **effective_power,
        },

        **cold_start,
        "horizon": horizon,
        "model_size_b": model_size_b,
        "param_breakdown": param_breakdown,
        "sweep_overrides": sweep_overrides,
    }

    del policy
    torch.cuda.empty_cache()
    return result


# ============================================================
# 主程式
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="VLA 通用效能檢測系統 v7（雙佇列偵測修正版）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    hw_info = get_hardware_info()
    print(f"===== VLA Benchmark: {cfg['model_name']} =====")
    print(f"Hardware: {hw_info['gpu_name']} ({hw_info['gpu_memory']})")

    all_results = []
    sweeps = cfg.get("sweeps", [{}])

    for sweep in sweeps:
        result = run_single_config(cfg, sweep_overrides=sweep if sweep else None)
        print(json.dumps(result, indent=2, default=str))
        all_results.append(result)

    output_path = args.output or f"vla_bench_{cfg['model_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w") as f:
        json.dump({
            "model_name": cfg["model_name"],
            "checkpoint_path": cfg["checkpoint_path"],
            "hardware": hw_info,
            "timestamp": datetime.now().isoformat(),
            "results": all_results,
        }, f, indent=2, default=str)
    print(f"\n完整結果已存至 {output_path}")


if __name__ == "__main__":
    main()
