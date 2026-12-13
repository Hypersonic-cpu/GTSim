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
    from workload.glm5 import assemble, read_routes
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
    program, output = assemble(
        model, trace, routes, layers, row, queries, options["layout"],
        options.get("index_layout", "fp8"), "HBM", sms,
    )
    params = program.bindings()
    return program.render(output), params, program.roles, {
        "phase": "prefill_replay",
        "model_sha256": sha256(model_path),
        "input_sha256": {name: sha256(path) for name, path in files.items()},
        "layers": layers,
        "positions": params["POSITIONS"],
    }


def synthetic_decode(options, inputs, execution, layer_specs=None):
    from workload.glm5 import (
        assemble, assemble_decode, checkpoint_layers, synthetic_decode_inputs,
    )
    from workload.glm5_trace import load_model, sha256
    from workload.layers import decoder_layers
    from workload.selection import selection_digest

    options = mapping(options, "software.parameters", {
        "model", "first_layer", "layers", "layout", "index_layout", "sms",
        "selector_cost", "top_k",
    })
    execution = mapping(execution, "execution", {
        "phase", "batch_size", "initial_context_length", "steps",
    })
    if execution.get("phase") != "decode":
        raise ValueError("synthetic decoder requires execution.phase: decode")
    requests, steps = execution["batch_size"], execution["steps"]
    inputs = mapping(inputs, "inputs", {"attention_selection", "expert_routing"})
    attention = mapping(inputs["attention_selection"], "attention_selection", {
        "provider", "distribution", "seed", "layer_overlap",
    })
    routing = mapping(inputs["expert_routing"], "expert_routing", {
        "provider", "distribution", "seed",
    })
    for spec in (attention, routing):
        if (spec.get("provider"), spec.get("distribution")) != ("synthetic", "uniform"):
            raise ValueError("GLM decode inputs require uniform synthetic providers")
    selector = mapping(options["selector_cost"], "selector_cost", {"scans", "refinement"})
    model_path = Path(options["model"])
    model = load_model(model_path)
    top_k = options.get("top_k", model["index_topk"])
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive")
    model["index_topk"] = top_k
    layer_plan = None if layer_specs is None else decoder_layers(layer_specs, model)
    if layer_plan is None:
        first, count = (options[name] for name in ("first_layer", "layers"))
        if (type(first) is not int or type(count) is not int
            or first < 0 or count < 1 or first + count > model["num_hidden_layers"]):
            raise ValueError("invalid synthetic decode layer interval")
        layers = list(range(first, first + count))
    else:
        if options.keys() & {"first_layer", "layers"}:
            raise ValueError("explicit layers replace the checkpoint layer interval")
        layers = list(layer_plan)
    sms = options["sms"]
    history = execution["initial_context_length"]
    scans, refinement = selector["scans"], selector["refinement"]
    if (any(type(n) is not int for n in (sms, history, scans, refinement, requests, steps))
        or refinement < 0 or min(sms, history, scans, requests, steps) < 1):
        raise ValueError("invalid synthetic decode geometry or selector cost")
    overlap = attention.get("layer_overlap")
    if overlap is not None and (
        type(overlap) is not int or not 0 <= overlap <= model["index_topk"]
    ):
        raise ValueError("layer_overlap must count IDs between zero and Top-K")
    layout, index_layout = options["layout"], options.get("index_layout", "fp8")
    contexts = {}
    if requests == steps == 1:
        trace, routes, selected = synthetic_decode_inputs(
            model, layers, history, attention["seed"], routing["seed"], scans, refinement,
            layer_overlap=overlap, layer_plan=layer_plan,
        )
        program, output = assemble(
            model, trace, routes, layers, 0, 1, layout, index_layout, "HBM", sms,
            layer_plan=layer_plan,
        )
        digest = selection_digest(selected)
    else:
        program, output, digest, contexts = assemble_decode(
            model, layer_plan or checkpoint_layers(model, layers), layout, index_layout, sms,
            history=history, requests=requests, steps=steps, attention_seed=attention["seed"],
            router_seed=routing["seed"], radix_scans=scans, refinement=refinement,
            layer_overlap=overlap,
        )
    params = program.bindings()
    return program.render(output), params, program.roles, {
        "phase": "decode",
        "model_sha256": sha256(model_path),
        "layers": layers,
        "positions": list(range(history, history + steps)),
        "selection_sha256": digest,
        "selector_cost": selector,
        "requests": requests,
        "hbf_read_contexts": contexts,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", type=Path)
    cli.add_argument("--runner", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    try:
        config = declaration(args.experiment, {
            "software", "hardware", "placement", "inputs", "execution",
        })
        software = declaration(Path(config["software"]), {
            "program", "builder", "parameters", "tensor_roles", "layers",
        })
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
        roles = mapping(software.get("tensor_roles", {}), "software.tensor_roles")
        if "builder" in software:
            if roles:
                raise ValueError("a workload builder declares the tensor roles")
            if software["builder"] == "glm5.trace_window":
                if "execution" in config:
                    raise ValueError("a trace window defines its execution through parameters")
                generated, parameters, roles, workload = trace_window(
                    parameters, config.get("inputs", {})
                )
            elif software["builder"] in {"glm5.synthetic_decode", "decoder.pre_norm_residual"}:
                layer_specs = software.get("layers")
                if software["builder"] == "decoder.pre_norm_residual" and layer_specs is None:
                    raise ValueError("decoder.pre_norm_residual requires software.layers")
                generated, parameters, roles, workload = synthetic_decode(
                    parameters, config.get("inputs", {}), config.get("execution", {}),
                    layer_specs,
                )
            else:
                raise ValueError(f"unknown workload builder: {software['builder']}")
            source = args.out / "workload.progir"
        else:
            source = Path(software["program"])
            if config.keys() & {"inputs", "execution"}:
                raise ValueError("a fixed program supplies inputs and execution through parameters")
        architecture = Path(hardware["architecture"])
        memory = Path(hardware["memory"])
        files = (architecture, memory, args.runner) if generated is not None else (
            source, architecture, memory, args.runner
        )
        for path in files:
            if not path.is_file():
                raise ValueError(f"missing required file: {path}")
        by_role = {}
        for name, role in roles.items():
            if role in placements:
                by_role[name] = placements[role]
        placements = {
            **by_role,
            **{name: tier for name, tier in placements.items() if name not in roles.values()},
        }
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
        cli.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    if generated is not None:
        source.write_text(generated)
    parameter_file = args.out / "parameters.json"
    placement_file = args.out / "placement.json"
    roles_file = args.out / "tensor_roles.json"
    write_json(parameter_file, parameters)
    write_json(placement_file, placements)
    write_json(roles_file, roles)
    write_json(args.out / "resolved_config.json", {
        "version": 1,
        "program": str(source),
        "parameters": parameters,
        "hardware": hardware,
        "placement": placements,
        "tensor_roles": roles,
        "workload": workload,
        "execution": config.get("execution"),
        "inputs": config.get("inputs"),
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
        "--tensor-roles", str(roles_file),
        "--runner", str(args.runner), "--out", str(args.out),
    ]
    if args.compile_only:
        command.append("--compile-only")
    if "layers" in workload:
        context_file = args.out / "hbf_read_contexts.json"
        write_json(context_file, workload.get("hbf_read_contexts") or {
            f"l{layer}_sparse_mla": [0, scope]
            for scope, layer in enumerate(workload["layers"])
        })
        command.extend(["--hbf-read-contexts", str(context_file)])
    run_qwen_simulations.main(command)
    if not args.compile_only:
        return json.loads((args.out / "result.json").read_text())["returncode"]


if __name__ == "__main__":
    sys.exit(main())
