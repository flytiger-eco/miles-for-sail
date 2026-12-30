"""Run the official cookbook SFT and RL recipes against a real Tinker gateway."""

import os
import shlex

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.lora.tinker_gateway import BASE_MODEL, prepare_gateway, running_gateway

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=400,
    suite="stage-c-8-gpu-h100",
    labels=["lora", "weight-update", "multi-lora"],
    hardware=["hopper"],
    num_gpus=8,
)


def execute():
    U = command_utils.default_config().create_backend()
    data_dir = os.environ.get("TINKER_COOKBOOK_DATA_DIR")
    cwd = f"cd {shlex.quote(data_dir)} && " if data_dir else ""
    client = shlex.quote(str(command_utils.repo_base_dir / "examples/multi_lora"))
    with running_gateway() as base_url:
        U.exec_command_cpu(
            f"{cwd}uv run --no-project --isolated --index https://download.pytorch.org/whl/cpu "
            f"--with-requirements {client}/requirements.txt "
            f"python {client}/run_client_recipes.py "
            f"--base-url {base_url} --base-model {BASE_MODEL} --mode both --steps 2"
        )
        U.exec_command_cpu(
            "uv run --no-project --isolated --index https://download.pytorch.org/whl/cpu "
            "--with-requirements examples/multi_lora/requirements.txt "
            "--with ./examples/multi_lora/tinker_agent "
            "python -I tests/e2e/lora/tinker_session_acceptance.py "
            f"--base-url {base_url} --base-model {BASE_MODEL}"
        )


if __name__ == "__main__":
    prepare_gateway()
    execute()
