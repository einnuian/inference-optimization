"""Synthetic launch metadata for tests of paired measurement evidence."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
from trial_protocol import measurement_protocol


def protocol_metadata(backend):
    protocol = measurement_protocol(backend)
    meta = {"backend": backend, "model": "hpml-target", "repetitions": 3, "temperature": 0, "max_new_tokens": 2048, "measurement_protocol": protocol,
            "recorder_sha256": protocol["source_sha256"]["trial_recorder.py"]}
    if backend == "transformers-team":
        meta["sglang_incremental"] = True
        meta["adapter_sha256"] = protocol["source_sha256"]["team_peagle_trial.py"]
        server = {"adapter_sha256": meta["adapter_sha256"], "torch_version": "2.6.0+cu124",
                  "cuda_version": "12.4", "transformers_version": "4.57.6", "python_version": "3.10.22",
                  "target_attention_implementation": "sdpa", "notebook_sha256": "test-notebook"}
    else:
        command = (["python", "-m", "sglang.launch_server", "--model-path", "/cache/target-revision",
                    "--context-length", "3328", "--max-running-requests", "1", "--disable-radix-cache"]
                   if backend == "sglang" else
                   ["python", "-m", "vllm.entrypoints.openai.api_server", "--model", "/cache/target-revision",
                    "--max-model-len", "3328", "--max-num-seqs", "1", "--no-enable-prefix-caching"])
        server = {"command": command, "environment": {}, "serving_mode": "optimized",
                  "max_concurrency": 1, "prefix_cache_enabled": False}
    meta["server_settings"] = server
    return meta
