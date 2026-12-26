"""Run a declared GTSim experiment from the repository root."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

import run_qwen_simulations
from workload.gemm import load_schedules
from workload.placement import resolve_placement
from workload.report import summarize
from workload.selection import SELECTION_FIELDS, selection_digest, selection_provider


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


def layer_metadata(layer_plan):
    return {
        "index_sources": {
            number: layer.index_source for number, layer in layer_plan.items()
        },
        "splits": {number: layer.splits for number, layer in layer_plan.items()},
    }


def trace_window(options, inputs, layer_specs=None, *, gemm_schedules=None):
    from workload.glm5 import assemble, checkpoint_layers, read_routes
    from workload.glm5_trace import load_model, load_trace, sha256
    from workload.layers import MOE_FFN, decoder_layers

    options = mapping(
        options,
        "software.parameters",
        {
            "model",
            "first_layer",
            "layers",
            "first_row",
            "queries",
            "layout",
            "index_layout",
            "sms",
            "splits",
        },
    )
    inputs = mapping(inputs, "inputs", {"attention_selection", "expert_routing"})
    files = {}
    for name in inputs:
        spec = mapping(inputs[name], name, {"provider", "path"})
        if spec.get("provider") != "trace":
            raise ValueError(f"{name} requires a trace provider for glm5.trace_window")
        files[name] = Path(spec["path"])

    model_path = Path(options["model"])
    model = load_model(model_path)
    trace = load_trace(files["attention_selection"], model)
    first = options.get("first_layer", 0)
    count = options.get("layers", 1)
    row = options.get("first_row", 0)
    queries = options["queries"]
    sms = options["sms"]
    splits = options.get("splits", 8)
    if any(type(n) is not int for n in (first, count, row, queries, sms, splits)):
        raise ValueError("layer, row, query, split and SM counts must be integers")
    if min(first, row) < 0 or min(count, queries, sms) <= 0:
        raise ValueError("layer and row starts must be nonnegative and counts positive")
    if layer_specs is None:
        layers = list(range(first, first + count))
        resolved_layers = checkpoint_layers(model, layers, splits)
    else:
        resolved_layers = decoder_layers(layer_specs, model)
        layers = list(resolved_layers)
    routed = [layer for layer, spec in resolved_layers.items() if spec.ffn == MOE_FFN]
    routes = (
        read_routes(files["expert_routing"], model, routed, row, queries)[0]
        if routed
        else {}
    )
    program, output = assemble(
        model,
        trace,
        routes,
        layers,
        row,
        queries,
        options["layout"],
        options.get("index_layout", "fp8"),
        "HBM",
        sms,
        layer_plan=resolved_layers,
        gemm_schedules=gemm_schedules,
    )
    params = program.bindings()
    selected = []
    for number, layer in resolved_layers.items():
        if layer.index_source == number:
            records = params[f"L{number}_SELECTION"]
            top_k = model["index_topk"]
            for query in range(queries):
                selected.append(
                    [
                        "attention",
                        0,
                        0,
                        number,
                        query,
                        records[query * top_k : (query + 1) * top_k],
                    ]
                )
        if number in routes:
            selected.extend(
                ["router", 0, 0, number, query, ids.tolist()]
                for query, ids in enumerate(routes[number])
            )
    return (
        program.render(output),
        params,
        program.roles,
        {
            "phase": "prefill_replay",
            "model": model["model"],
            "model_sha256": sha256(model_path),
            "input_sha256": {name: sha256(path) for name, path in files.items()},
            "layers": layers,
            "positions": params["POSITIONS"],
            "attention_work_items": program.attention_work_items,
            "selection_records": selected,
            **layer_metadata(resolved_layers),
        },
    )


def decoder(
    options,
    inputs,
    execution,
    layer_specs=None,
    index_key_alignment=1,
    *,
    gemm_schedules=None,
):
    from workload.glm5 import assemble_decode, checkpoint_layers
    from workload.glm5_trace import load_model, sha256
    from workload.layers import decoder_layers

    options = mapping(
        options,
        "software.parameters",
        {
            "model",
            "first_layer",
            "layers",
            "layout",
            "index_layout",
            "sms",
            "selector_cost",
            "top_k",
        },
    )
    execution = mapping(
        execution,
        "execution",
        {
            "phase",
            "batch_size",
            "initial_context_length",
            "initial_context_lengths",
            "steps",
            "layer_count",
        },
    )
    if execution.get("phase") != "decode":
        raise ValueError("decoder requires execution.phase: decode")
    requests, steps = execution["batch_size"], execution["steps"]
    inputs = mapping(
        inputs, "inputs", {"attention_selection", "expert_routing", "selector_cost"}
    )
    providers, input_hashes = {}, {}
    for stream, prefix in (
        ("attention", "attention_selection"),
        ("router", "expert_routing"),
    ):
        providers[stream], digest = selection_provider(inputs[prefix])
        if digest is not None:
            input_hashes[prefix] = digest
    selector = mapping(
        options["selector_cost"], "selector_cost", {"scans", "refinement"}
    )
    model_path = Path(options["model"])
    model = load_model(model_path)
    top_k = options.get("top_k", model["index_topk"])
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive")
    model["index_topk"] = top_k
    layer_plan = None if layer_specs is None else decoder_layers(layer_specs, model)
    if layer_plan is None:
        first = options["first_layer"]
        count = execution.get("layer_count", options.get("layers"))
        if (
            type(first) is not int
            or type(count) is not int
            or first < 0
            or count < 1
            or first + count > model["num_hidden_layers"]
        ):
            raise ValueError("invalid decode layer interval")
        layers = list(range(first, first + count))
    else:
        if options.keys() & {"first_layer", "layers"} or "layer_count" in execution:
            raise ValueError("explicit layers replace the checkpoint layer interval")
        layers = list(layer_plan)
    if layer_plan is None:
        layer_plan = checkpoint_layers(model, layers)
    sms = options["sms"]
    if ("initial_context_length" in execution) == (
        "initial_context_lengths" in execution
    ):
        raise ValueError(
            "set one of initial_context_length and initial_context_lengths"
        )
    lengths = execution.get("initial_context_lengths")
    if lengths is not None and (
        not isinstance(lengths, list)
        or len(lengths) != requests
        or not lengths
        or any(type(n) is not int or n < 1 for n in lengths)
    ):
        raise ValueError(
            "initial_context_lengths requires one positive integer per request"
        )
    history = (
        max(lengths) if lengths is not None else execution["initial_context_length"]
    )
    scans, refinement = selector["scans"], selector["refinement"]
    if (
        any(
            type(n) is not int
            for n in (sms, history, scans, refinement, requests, steps)
        )
        or refinement < 0
        or min(sms, history, scans, requests, steps) < 1
    ):
        raise ValueError("invalid decode geometry or selector cost")
    if "selector_cost" in inputs:
        cost_path = Path(inputs["selector_cost"])
        rows = mapping(
            json.loads(cost_path.read_text()),
            "inputs.selector_cost",
            {"scans", "refinement"},
        )
        for key, minimum in (("scans", 1), ("refinement", 0)):
            values = rows[key]
            if (
                not isinstance(values, list)
                or len(values) != steps
                or any(
                    not isinstance(row, list)
                    or len(row) != requests
                    or any(type(value) is not int or value < minimum for value in row)
                    for row in values
                )
            ):
                raise ValueError(
                    f"selector {key} requires one valid value per step and request"
                )
        scans, refinement = rows["scans"], rows["refinement"]
        input_hashes["selector_cost"] = sha256(cost_path)
        selector = {"path": str(cost_path)}
    layout, index_layout = options["layout"], options.get("index_layout", "fp8")
    program, output, selected, contexts = assemble_decode(
        model,
        layer_plan,
        layout,
        index_layout,
        sms,
        history=lengths if lengths is not None else history,
        requests=requests,
        steps=steps,
        providers=providers,
        radix_scans=scans,
        refinement=refinement,
        index_key_alignment=index_key_alignment,
        gemm_schedules=gemm_schedules,
    )
    params = program.bindings()
    return (
        program.render(output),
        params,
        program.roles,
        {
            "phase": "decode",
            "model": model["model"],
            "model_source": model.get("config_source"),
            "model_sha256": sha256(model_path),
            "layers": layers,
            "positions": list(range(history, history + steps)),
            "initial_context_lengths": lengths or [history] * requests,
            "attention_work_items": program.attention_work_items,
            "selection_records": selected,
            "input_sha256": input_hashes,
            "selector_cost": selector,
            "requests": requests,
            "hbf_read_contexts": contexts,
            **layer_metadata(layer_plan),
        },
    )


def kimi_recurrent(options, execution):
    from workload.kimi import recurrent_window

    options = mapping(options, "software.parameters", {"model", "layers", "sms"})
    execution = mapping(execution, "execution", {"phase", "batch_size", "steps"})
    if execution.get("phase") != "decode":
        raise ValueError("the KDA recurrence probe requires execution.phase: decode")
    path = Path(options["model"])
    model = json.loads(path.read_text())
    program, output = recurrent_window(
        model,
        options["layers"],
        execution["batch_size"],
        execution["steps"],
        options["sms"],
    )
    return (
        program.render(output),
        program.bindings(),
        program.roles,
        {
            "phase": "decode",
            "scope": "projected KDA recurrent update and output contraction",
            "model": model["model"],
            "model_sha256": run_qwen_simulations.sha(path),
            "model_source": model["config_source"],
            "layers": options["layers"],
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", type=Path)
    cli.add_argument("--runner", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compile-only", action="store_true")
    cli.add_argument("--measure-operation", action="append", default=[])
    cli.add_argument("--progress", action="store_true")
    cli.add_argument("--max-cycles", type=int)
    cli.add_argument("--oracle", choices=("indexer_read", "top_k", "main_kv_read"))
    cli.add_argument("--tensor-layouts", type=Path)
    cli.add_argument("--allow-gemm-tuning-transfer", action="store_true")
    args = cli.parse_args()
    try:
        config = declaration(
            args.experiment,
            {
                "software",
                "hardware",
                "placement",
                "inputs",
                "execution",
                "measure_selector",
                "gemm_tuning",
            },
        )
        software_path = Path(config["software"])
        software = declaration(
            software_path,
            {
                "program",
                "builder",
                "parameters",
                "tensor_roles",
                "layers",
            },
        )
        hardware = mapping(config["hardware"], "hardware", {"architecture", "memory"})
        parameters = software.get("parameters", {})
        if isinstance(parameters, str):
            parameters = json.loads(Path(parameters).read_text())
        parameters = mapping(parameters, "parameters")
        placements, index_key_alignment = resolve_placement(
            mapping(config.get("placement", {}), "placement")
        )
        if index_key_alignment != 1 and software.get("builder") not in {
            "decoder.checkpoint",
            "decoder.pre_norm_residual",
            "glm5.synthetic_decode",
        }:
            raise ValueError("indexer request alignment requires a batched DSA decoder")
        if ("program" in software) == ("builder" in software):
            raise ValueError("software requires exactly one of program and builder")
        architecture = Path(hardware["architecture"])
        memory = Path(hardware["memory"])
        tuning_path = None
        gemm_schedules = None
        if "gemm_tuning" in config:
            if software.get("builder") not in {
                "glm5.trace_window",
                "glm5.synthetic_decode",
                "decoder.pre_norm_residual",
                "decoder.checkpoint",
            }:
                raise ValueError("gemm_tuning requires a GLM decoder builder")
            if "HBF" in placements.values() and not args.allow_gemm_tuning_transfer:
                raise ValueError("gemm_tuning requires Full-HBM placement")
            tuning_path = Path(config["gemm_tuning"])
            gemm_schedules = load_schedules(
                tuning_path,
                architecture,
                memory,
                verify_profile=not args.allow_gemm_tuning_transfer,
            )
        generated = None
        workload = {}
        roles = mapping(software.get("tensor_roles", {}), "software.tensor_roles")
        if "builder" in software:
            if roles:
                raise ValueError("a workload builder declares the tensor roles")
            if software["builder"] == "glm5.trace_window":
                if "execution" in config:
                    raise ValueError(
                        "a trace window defines its execution through parameters"
                    )
                generated, parameters, roles, workload = trace_window(
                    parameters,
                    config.get("inputs", {}),
                    software.get("layers"),
                    gemm_schedules=gemm_schedules,
                )
            elif software["builder"] in {
                "glm5.synthetic_decode",
                "decoder.pre_norm_residual",
                "decoder.checkpoint",
            }:
                layer_specs = software.get("layers")
                if (
                    software["builder"] == "decoder.pre_norm_residual"
                    and layer_specs is None
                ):
                    raise ValueError(
                        "decoder.pre_norm_residual requires software.layers"
                    )
                if (
                    software["builder"] == "decoder.checkpoint"
                    and layer_specs is not None
                ):
                    raise ValueError("decoder.checkpoint uses the model layer pattern")
                generated, parameters, roles, workload = decoder(
                    parameters,
                    config.get("inputs", {}),
                    config.get("execution", {}),
                    layer_specs,
                    index_key_alignment,
                    gemm_schedules=gemm_schedules,
                )
            elif software["builder"] == "kimi.forward":
                from workload.kimi import forward_from_config

                if "layers" in software:
                    raise ValueError("kimi.forward uses the checkpoint layer pattern")
                generated, parameters, roles, workload = forward_from_config(
                    parameters,
                    config.get("execution", {}),
                    config.get("inputs", {}),
                )
            elif software["builder"] == "kimi.kda_recurrent":
                if "inputs" in config or "layers" in software:
                    raise ValueError(
                        "the KDA recurrence probe defines its inputs and layer window in software.parameters"
                    )
                generated, parameters, roles, workload = kimi_recurrent(
                    parameters, config.get("execution", {})
                )
            else:
                raise ValueError(f"unknown workload builder: {software['builder']}")
            source = args.out / "workload.progir"
        else:
            source = Path(software["program"])
            if config.keys() & {"inputs", "execution"}:
                raise ValueError(
                    "a fixed program supplies inputs and execution through parameters"
                )
        files = (
            (architecture, memory, args.runner)
            if generated is not None
            else (source, architecture, memory, args.runner)
        )
        for path in files:
            if not path.is_file():
                raise ValueError(f"missing required file: {path}")
        measure_selector = config.get(
            "measure_selector", bool(workload.get("index_sources"))
        )
        if type(measure_selector) is not bool:
            raise ValueError("measure_selector must be a boolean")
        by_role = {}
        for name, role in roles.items():
            if role in placements:
                by_role[name] = placements[role]
        placements = {
            **by_role,
            **{
                name: tier
                for name, tier in placements.items()
                if name not in roles.values()
            },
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
    selected = workload.pop("selection_records", None)
    if selected is not None:
        workload["selection_sha256"] = selection_digest(selected)
        write_json(
            args.out / "selection.json",
            {
                "version": 1,
                "fields": SELECTION_FIELDS,
                "records": selected,
            },
        )
    tuning_metadata = {}
    if tuning_path is not None:
        tuning_metadata["gemm_tuning"] = {
            "path": str(tuning_path),
            "sha256": run_qwen_simulations.sha(tuning_path),
        }
    write_json(
        args.out / "resolved_config.json",
        {
            "version": 1,
            "program": str(source),
            "parameters": parameters,
            "hardware": hardware,
            "placement": placements,
            "tensor_roles": roles,
            "workload": workload,
            "software_sha256": run_qwen_simulations.sha(software_path),
            **tuning_metadata,
            "workload_sha256": run_qwen_simulations.sha(source),
            "parameters_sha256": run_qwen_simulations.sha(parameter_file),
            "execution": config.get("execution"),
            "inputs": config.get("inputs"),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dependencies": subprocess.check_output(
                ["git", "submodule", "status", "--recursive"], text=True
            ).splitlines(),
            "command": sys.argv,
        },
    )
    command = [
        "--source",
        str(source),
        "--params",
        str(parameter_file),
        "--architecture",
        str(architecture),
        "--memory",
        str(memory),
        "--tensor-placements",
        str(placement_file),
        "--tensor-roles",
        str(roles_file),
        "--runner",
        str(args.runner),
        "--out",
        str(args.out),
    ]
    if args.compile_only:
        command.append("--compile-only")
    if args.tensor_layouts is not None:
        command.extend(["--tensor-layouts", str(args.tensor_layouts)])
    if args.progress:
        command.append("--progress")
    if args.max_cycles is not None:
        command.extend(["--max-cycles", str(args.max_cycles)])
    for operation in args.measure_operation:
        command.extend(["--measure-operation", operation])
    if args.oracle == "top_k":
        command.extend(["--ideal-launch-suffix", "_index_topk"])
    elif args.oracle:
        role = {"indexer_read": "index_key_history", "main_kv_read": "main_kv_history"}
        command.extend(["--ideal-read-role", role[args.oracle]])
    if measure_selector and args.oracle is None:
        for operation in ("topk_out", "kv_row", "new_row", "cached", "staged"):
            command.extend(["--measure-memory-operation", operation])
    if workload.get("index_sources"):
        context_file = args.out / "hbf_read_contexts.json"
        contexts = workload.get("hbf_read_contexts")
        if contexts:
            next_layer = dict(zip(workload["layers"], workload["layers"][1:]))
            for step, layer in (
                (step, layer)
                for step in range(len(workload["positions"]))
                for layer in next_layer
            ):
                launch = f"s{step}_l{layer}_sparse_mla"
                pair = [f"l{layer}_kv_history", f"l{next_layer[layer]}_kv_history"]
                if all(placements.get(tensor) == "HBF" for tensor in pair):
                    contexts[launch] = [*contexts[launch], *pair]
        write_json(
            context_file,
            contexts
            or {
                f"l{layer}_sparse_mla": [0, scope]
                for scope, layer in enumerate(workload["layers"])
            },
        )
        command.extend(["--hbf-read-contexts", str(context_file)])
    status = args.out / "run_status.json"
    write_json(status, {"status": "running"})
    try:
        run_qwen_simulations.main(command)
        if not args.compile_only:
            result = json.loads((args.out / "result.json").read_text())
            write_json(args.out / "metrics.json", summarize(result["timing"], workload))
    except (Exception, SystemExit) as error:
        write_json(status, {"status": "failed", "error": str(error)})
        raise
    write_json(status, {"status": "compiled" if args.compile_only else "completed"})


if __name__ == "__main__":
    sys.exit(main())
