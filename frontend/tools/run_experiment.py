"""Run a declared GTSim experiment from the repository root."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

import run_qwen_simulations


def mapping(value, name, allowed=None):
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise ValueError(f"unknown fields in {name}: {', '.join(sorted(unknown))}")
    return value


def declaration(path, allowed):
    value = mapping(yaml.safe_load(path.read_text()), str(path), allowed | {"version"})
    if type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError(f"{path} requires version: 1")
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", type=Path)
    cli.add_argument("--runner", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    try:
        config = declaration(args.experiment, {"software", "hardware", "placement"})
        software = declaration(Path(config["software"]), {"program", "parameters"})
        hardware = mapping(config["hardware"], "hardware", {"architecture", "memory"})
        parameters = software.get("parameters", {})
        if isinstance(parameters, str):
            parameters = json.loads(Path(parameters).read_text())
        parameters = mapping(parameters, "parameters")
        placements = mapping(config.get("placement", {}), "placement")
        source = Path(software["program"])
        architecture = Path(hardware["architecture"])
        memory = Path(hardware["memory"])
        for path in (source, architecture, memory, args.runner):
            if not path.is_file():
                raise ValueError(f"missing required file: {path}")
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
        cli.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    parameter_file = args.out / "parameters.json"
    placement_file = args.out / "placement.json"
    write_json(parameter_file, parameters)
    write_json(placement_file, placements)
    write_json(args.out / "resolved_config.json", {
        "version": 1,
        "program": str(source),
        "parameters": parameters,
        "hardware": hardware,
        "placement": placements,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dependencies": subprocess.check_output(
            ["git", "submodule", "status", "--recursive"], text=True
        ).splitlines(),
        "command": sys.argv,
    })
    command = [
        "--source", str(source), "--params", str(parameter_file),
        "--architecture", str(architecture), "--memory", str(memory),
        "--tensor-placements", str(placement_file),
        "--runner", str(args.runner), "--out", str(args.out),
    ]
    if args.compile_only:
        command.append("--compile-only")
    run_qwen_simulations.main(command)
    if not args.compile_only:
        return json.loads((args.out / "result.json").read_text())["returncode"]


if __name__ == "__main__":
    sys.exit(main())
