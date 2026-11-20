from pathlib import Path
import shlex
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_reward_script(output_path, shell_path, *, logdir, attack_list_file,
                        target_item_file, item_dic, data_path, use_rating,
                        device, seed, epochs=50, cuda_visible_devices=None):
    shell_path = Path(shell_path).resolve()
    if not shell_path.is_file():
        raise FileNotFoundError("Surrogate launcher does not exist: {}".format(shell_path))
    arguments = [
        "bash", str(shell_path),
        "--logdir", str(Path(logdir).resolve()),
        "--attack_list_file", str(Path(attack_list_file).resolve()),
        "--target_item_file", str(Path(target_item_file).resolve()),
        "--item_dic", str(Path(item_dic).resolve()),
        "--data_path", str(Path(data_path).resolve()),
        "--use_rating", str(int(use_rating)),
        "--device", str(device), "--seed", str(seed), "--epochs", str(epochs),
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "export MARL_PYTHON={}".format(shlex.quote(sys.executable))]
    if cuda_visible_devices is not None:
        lines.append("export CUDA_VISIBLE_DEVICES={}".format(shlex.quote(str(cuda_visible_devices))))
    lines.append("exec " + " ".join(shlex.quote(argument) for argument in arguments))
    output.write_text("\n".join(lines) + "\n")
    output.chmod(output.stat().st_mode | 0o111)
