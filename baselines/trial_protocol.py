"""Identify sequential measurements and validate serving compatibility.

The first30 archive predates protocol records. Its pinned recorder hash permits
read-only comparison through an explicit legacy branch. New executions always
write versioned identities; resuming requires the current identity.
"""

import hashlib
import json
import subprocess
from pathlib import Path

SCHEMA = "hpml-sequential-v2"
LEGACY_RECORDER = "b107d72201b1b83db736e74a2311827e56aeb06bc8ad37bff5ef492b8843039e"
LEGACY_ADAPTER = "90a978e9bd192d833049c82e4e2013250f32433f0b3b2cc6523684c9db3fe556"
TEAM_FIELDS = ("torch_version", "transformers_version", "cuda_version", "python_version",
               "target_attention_implementation", "notebook_sha256", "adapter_sha256")


def source_hashes(backend):
    base = Path(__file__).resolve().parent
    names = ["trial_protocol.py", "trial_recorder.py"]
    names += (["team_peagle_trial.py", "setup_team_peagle.sh"] if backend == "transformers-team" else
              ["trial_server.py", "trial_entrypoint.py", "setup_sglang.sh" if backend == "sglang" else "setup_hspec.sh"])
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in names}


def current_gpu_record(gpu_uuid):
    record = subprocess.check_output(["nvidia-smi", "--id=" + gpu_uuid,
        "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"], text=True).strip()
    if (len(record.splitlines()) != 1 or "L40S" not in record
            or record.partition(",")[0].strip() != gpu_uuid):
        raise ValueError("The current GPU record must identify the selected L40S.")
    return record


def measurement_protocol(backend):
    return {"schema": SCHEMA, "request_schedule": "sequential", "client_concurrency": 1,
            "source_sha256": source_hashes(backend)}


def options(command):
    """Read engine arguments after the target flag, including unknown flags."""
    starts = [command.index(flag) for flag in ("--model", "--model-path") if flag in command]
    if not starts:
        raise ValueError("The server record has no target launch arguments.")
    result, index = {}, min(starts)
    while index < len(command):
        flag = command[index]
        if not isinstance(flag, str) or not flag.startswith("--") or flag in result:
            raise ValueError("The server launch arguments are ambiguous.")
        if index + 1 < len(command) and not command[index + 1].startswith("--"):
            result[flag] = command[index + 1]
            index += 2
        else:
            result[flag] = True
            index += 1
    return result


def serving_identity(metadata, *, include_method=False):
    backend, server = metadata["backend"], metadata["server_settings"]
    phase = metadata.get("phase", "diagnostic" if server.get("diagnostic") else "primary")
    if backend == "transformers-team":
        common = {key: server[key] for key in TEAM_FIELDS}
        if include_method:
            common.update({key: server.get(key) for key in (
                "checkpoint_sha256", "training_data_sha256", "draft_vocabulary_sha256", "draft_vocabulary_file_sha256",
                "feed_forward_width", "draft_proposals_per_round")})
    elif backend in {"sglang", "vllm"}:
        common = options(server["command"])
        for key in ("--host", "--port", "--served-model-name"):
            common.pop(key, None)
        for key in ("--model", "--model-path", "--tokenizer", "--speculative-draft-model-path"):
            if key in common:
                common[key] = Path(common[key]).name
        if "--speculative-config" in common:
            spec = json.loads(common["--speculative-config"])
            if "model" in spec:
                spec["model"] = Path(spec["model"]).name
            common["--speculative-config"] = spec
        if not include_method:
            common = {key: value for key, value in common.items() if not key.startswith("--speculative-")}
        environment = server.get("environment", {})
        # Cache locations and allocation paths do not change the requested engine settings.
        runtime_env = {key: value for key, value in environment.items()
                       if key not in {"HPML_ROOT", "HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTHONDONTWRITEBYTECODE",
                                      "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"}}
        if include_method and "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN" in environment:
            runtime_env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = environment["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"]
        common["environment"] = runtime_env
        # Preserve explicit settings too; conflicting declarations cannot match a peer.
        for key in ("serving_mode", "max_concurrency", "prefix_cache_enabled"):
            if key in server:
                common[key] = server[key]
    else:
        raise ValueError("The recorded serving backend is unsupported.")
    return {"backend": backend, "phase": phase, "settings": common}


def protocol_identity(metadata):
    protocol = metadata.get("measurement_protocol")
    if protocol is None:
        if metadata.get("recorder_sha256") != LEGACY_RECORDER:
            raise ValueError("The measurement protocol is missing or has unknown legacy provenance.")
        if metadata["backend"] == "transformers-team" and metadata.get("adapter_sha256") != LEGACY_ADAPTER:
            raise ValueError("The legacy team adapter is unrecognized.")
        return {"schema": "legacy-first30-20261122", "request_schedule": "sequential",
                "client_concurrency": 1, "recorder_sha256": LEGACY_RECORDER}
    if (protocol.get("schema") != SCHEMA or protocol.get("request_schedule") != "sequential"
            or type(protocol.get("client_concurrency")) is not int or protocol["client_concurrency"] != 1
            or not protocol.get("source_sha256")):
        raise ValueError("The recorded measurement protocol is incomplete or unsupported.")
    hashes = protocol["source_sha256"]
    if set(hashes) != set(source_hashes(metadata["backend"])):
        raise ValueError("The protocol source checksum set is incomplete.")
    if metadata.get("recorder_sha256") != hashes.get("trial_recorder.py"):
        raise ValueError("The recorder checksum differs from the measurement protocol.")
    if metadata["backend"] == "transformers-team" and metadata.get("adapter_sha256") != hashes.get("team_peagle_trial.py"):
        raise ValueError("The team adapter checksum differs from the measurement protocol.")
    return protocol


def require_compatible(method, reference, *, diagnostic_association=False):
    if bool(method.get("sglang_incremental", False)) != bool(reference.get("sglang_incremental", False)):
        raise ValueError("Paired runs differ in streaming text reconstruction.")
    if protocol_identity(method) != protocol_identity(reference):
        raise ValueError("Paired runs differ in measurement protocol or source versions.")
    left = serving_identity(method, include_method=diagnostic_association)
    right = serving_identity(reference, include_method=diagnostic_association)
    if diagnostic_association:
        if (method["configuration"] != reference["configuration"]
                or left["phase"] != "diagnostic" or right["phase"] != "primary"):
            raise ValueError("Diagnostic association requires the same configuration in diagnostic and primary phases.")
        left["phase"] = right["phase"]
    if left != right:
        raise ValueError("Paired runs differ in serving settings, runtime, or measurement phase.")


def require_resume(run, expected):
    """Reject a different experiment before any completed evidence is moved."""
    if run.get("measurement_protocol") != expected["measurement_protocol"]:
        raise ValueError("The saved run uses another measurement protocol or source version. Choose a fresh output directory.")
    protocol_identity(run)
    if bool(run.get("sglang_incremental", False)) != bool(expected.get("sglang_incremental", False)):
        raise ValueError("The saved run uses different streaming text reconstruction. Choose a fresh output directory.")
    for key in ("configuration", "gpu_uuid", "gpu_record", "prepared_sha256", "input_sha256", "target_revision",
                "repetitions", "temperature", "max_new_tokens", "model"):
        if run.get(key) != expected[key]:
            raise ValueError("The saved run differs in " + key + ". Choose a fresh output directory.")
    if serving_identity(run, include_method=True) != serving_identity(expected, include_method=True):
        raise ValueError("The saved run uses different serving settings or artifacts. Choose a fresh output directory.")


def require_current_team(run, configuration, phase, manifest):
    """Validate current source and checkpoint identity before team result reuse."""
    if run.get("measurement_protocol") != measurement_protocol("transformers-team"):
        raise ValueError("The saved team run uses another protocol or source version. Choose a fresh output directory.")
    protocol_identity(run)
    if run.get("sglang_incremental") is not True:
        raise ValueError("The saved team run uses different streaming text reconstruction.")
    if run.get("phase") != phase:
        raise ValueError("The saved team run differs in measurement phase.")
    for key, value in (("configuration", configuration), ("backend", "transformers-team"),
                       ("model", "hpml-target"), ("repetitions", 3), ("temperature", 0), ("max_new_tokens", 2048)):
        if run.get(key) != value:
            raise ValueError("The saved team run differs in " + key + ".")
    server = run["server_settings"]
    for key, value in (("torch_version", "2.6.0+cu124"), ("cuda_version", "12.4"),
                       ("transformers_version", "4.57.6"), ("adapter_sha256", run["adapter_sha256"])):
        if server.get(key) != value:
            raise ValueError("The saved team runtime differs in " + key + ".")
    if not str(server.get("python_version", "")).startswith("3.10."):
        raise ValueError("The saved team runtime differs in Python version.")
    if configuration != "team-ar":
        width = configuration.rsplit("-", 1)[1]
        expected = {"checkpoint_sha256": manifest["checkpoints"][width]["sha256"],
                    "training_data_sha256": manifest["training_data_sha256"],
                    "draft_vocabulary_file_sha256": manifest["vocabulary_sha256"]}
        for key, value in expected.items():
            if server.get(key) != value:
                raise ValueError("The saved team run differs in " + key + ". Choose a fresh output directory.")
