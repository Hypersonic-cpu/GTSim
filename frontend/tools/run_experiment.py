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


def trace_window(options, inputs):
    from workload.glm5 import build, read_routes
    from workload.glm5_trace import load_model, load_trace, sha256

    options = mapping(options, "software.parameters", {
        "model", "first_layer", "layers", "first_row", "queries", "layout",
        "index_layout", "sms",
    })
    inputs = mapping(inputs, "inputs", {"attention_selection", "expert_routing"})
    files = {}
    for name in ("attention_selection", "expert_routing"):
        spec = mapping(inputs[name], name, {"provider", "path"})
        if spec.get("provider") != "trace":
            raise ValueError(f"{name} requires a trace provider for glm5.trace_window")
        files[name] = Path(spec["path"])

    model_path = Path(options["model"])
    model = load_model(model_path)
    trace = load_trace(files["attention_selection"], model)
    first = options["first_layer"]
    count = options["layers"]
    row = options.get("first_row", 0)
    queries = options["queries"]
    sms = options["sms"]
    if any(type(n) is not int for n in (first, count, row, queries, sms)):
        raise ValueError("layer, row, query and SM counts must be integers")
    if min(first, row) < 0 or min(count, queries, sms) <= 0:
        raise ValueError("layer and row starts must be nonnegative and counts positive")
    layers = list(range(first, first + count))
    routes, _ = read_routes(files["expert_routing"], model, layers, row, queries)
    program, params = build(
        model, trace, routes, layers, row, queries, options["layout"],
        options.get("index_layout", "fp8"), "HBM", sms,
    )
    return program, params, {
        "phase": "prefill_replay",
        "model_sha256": sha256(model_path),
        "input_sha256": {name: sha256(path) for name, path in files.items()},
        "layers": layers,
        "positions": params["POSITIONS"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", type=Path)
    cli.add_argument("--runner", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    try:
        config = declaration(args.experiment, {"software", "hardware", "placement", "inputs"})
        software = declaration(Path(config["software"]), {"program", "builder", "parameters"})
        hardware = mapping(config["hardware"], "hardware", {"architecture", "memory"})
        parameters = software.get("parameters", {})
        if isinstance(parameters, str):
            parameters = json.loads(Path(parameters).read_text())
        parameters = mapping(parameters, "parameters")
        placements = mapping(config.get("placement", {}), "placement")
        if ("program" in software) == ("builder" in software):
            raise ValueError("software requires exactly one of program and builder")
        generated = None
        workload = {}
        if "builder" in software:
            if software["builder"] != "glm5.trace_window":
                raise ValueError(f"unknown workload builder: {software['builder']}")
            generated, parameters, workload = trace_window(parameters, config.get("inputs", {}))
            source = args.out / "workload.progir"
        else:
            source = Path(software["program"])
            if "inputs" in config:
                raise ValueError("a fixed program supplies its inputs through parameters")
        architecture = Path(hardware["architecture"])
        memory = Path(hardware["memory"])
        files = (architecture, memory, args.runner) if generated is not None else (
            source, architecture, memory, args.runner
        )
        for path in files:
            if not path.is_file():
                raise ValueError(f"missing required file: {path}")
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
        cli.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    if generated is not None:
        source.write_text(generated)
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
        "workload": workload,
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
