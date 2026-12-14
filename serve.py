"""Start a local vLLM server for the two public model families."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import os

CONF = json.loads((Path(__file__).parent / "archive/protocol.json").read_text())


def command(model, port, path=None):
    config = CONF["models"][model]
    options = CONF["engine"]
    params = CONF["sampling"]
    out = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(path or config["model"]),
        "--served-model-name",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-impl",
        "vllm",
        "--load-format",
        "safetensors",
        "--enforce-eager",
    ]
    if path is not None:
        out.extend(
            [
                "--chat-template",
                str(path / "chat_template.jinja"),
                "--tokenizer",
                str(path),
            ]
        )
    if path is None:
        out.extend(
            [
                "--revision",
                config["revision"],
                "--tokenizer-revision",
                config["revision"],
            ]
        )
    for key in (
        "dtype",
        "max_model_len",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "generation_config",
        "chat_template_content_format",
    ):
        out.extend(["--" + key.replace("_", "-"), str(options[key])])
    out.extend(
        [
            "--seed",
            str(params["seed"]),
            "--max-num-seqs",
            str(options["concurrency"]),
            "--limit-mm-per-prompt",
            json.dumps(options["limit_mm_per_prompt"]),
        ]
    )
    image = config["profile"]["mm_processor_kwargs"]
    if image:
        out.extend(["--mm-processor-kwargs", json.dumps(image)])
    if model == "internvl":
        if path is None:
            out.extend(["--code-revision", config["revision"]])
        out.append("--trust-remote-code")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen-base", "internvl"])
    p.add_argument(
        "--path", type=Path, help="Optional pre-downloaded, verified model directory"
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--show", action="store_true", help="Preview arguments without running vLLM"
    )
    p.add_argument(
        "--allow-internvl-code",
        action="store_true",
        help="Allow the pinned InternVL implementation after code review",
    )
    a = p.parse_args()
    args = command(a.model, a.port, a.path)
    if a.show:
        print(json.dumps(args))
        sys.exit()
    if a.model == "internvl" and not a.allow_internvl_code:
        p.error("Inspect the pinned model code and opt in using --allow-internvl-code.")
    if a.path and not a.path.is_dir():
        p.error("--path must be a model directory")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    subprocess.run(args, check=True)
