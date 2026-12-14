"""Assemble a recurrent KDA timing window using projected-token inputs."""

import json
from pathlib import Path

from .decoder_block import DecoderBlock
from .glm5 import DecodeStep, MlaBlock, decoder_program
from .glm5_trace import kv_entry_bytes, sha256
from .layers import fields
from .program import Program
from .selection import SelectionHistory, SelectionQuery, selection_provider


def recurrent_window(model, layers, requests, steps, sms):
    config = model["linear_attn_config"]
    heads, width = config["num_heads"], config["head_dim"]
    if (
        not layers
        or sorted(set(layers)) != layers
        or set(layers) - set(config["kda_layers"])
    ):
        raise ValueError("select ordered, one-based KDA layers from the checkpoint")
    if any(type(n) is not int or n < 1 for n in (requests, steps, sms)):
        raise ValueError("request, step and SM counts must be positive integers")
    program = Program("kimi_kda_recurrent")
    for step in range(steps):
        for request in range(requests):
            for layer in layers:
                state = f"r{request}_l{layer}"
                name = f"s{step}_{state}"
                previous = (
                    f"{state}_initial"
                    if step == 0
                    else f"{state}_state{(step - 1) % 2}"
                )
                next_state = f"{state}_state{step % 2}"
                program.tensor(
                    previous,
                    heads * width,
                    width,
                    "fp32",
                    external=step == 0,
                    shared=step > 0,
                    role="recurrent_state",
                )
                program.tensor(
                    next_state,
                    heads * width,
                    width,
                    "fp32",
                    shared=True,
                    role="recurrent_state",
                )
                inputs = []
                for tag, columns, dtype in (
                    ("q", heads * width, "bf16"),
                    ("key", heads * width, "bf16"),
                    ("value", heads * width, "bf16"),
                    ("gate", heads * width, "fp32"),
                    ("beta", heads, "fp32"),
                ):
                    tensor = f"{name}_{tag}"
                    program.tensor(tensor, 1, columns, dtype, external=True)
                    inputs.append(tensor)
                output = f"{name}_output"
                program.tensor(output, 1, heads * width)
                program.launch(
                    f"{name}_kda",
                    "kda_recurrent",
                    [*inputs, previous],
                    [output, next_state],
                    B=1,
                    HEADS=heads,
                    D=width,
                    NUM_SMS=sms,
                    NORMALIZE_QK=0,
                )
    return program, output


class KdaBlock(DecoderBlock):
    def __init__(self, program, model, layer, batch_size, sms, step):
        super().__init__(
            program,
            model,
            layer,
            batch_size,
            sms,
            prefix=step.prefix,
            persistent=True,
        )
        profile = model["linear_attn_config"]
        self.heads = profile["num_heads"]
        self.width = profile["head_dim"]
        self.taps = profile["short_conv_kernel_size"]
        self.step = step.step

    def state_pair(self, name, rows, cols, dtype):
        state = self.state_name(name)
        next_state = f"{state}_{self.step % 2}"
        previous = f"{state}_{(self.step - 1) % 2}" if self.step else f"{state}_initial"
        self.p.tensor(
            previous,
            rows,
            cols,
            dtype,
            external=self.step == 0,
            shared=True,
            role="recurrent_state",
        )
        self.p.tensor(
            next_state, rows, cols, dtype, shared=True, role="recurrent_state"
        )
        return previous, next_state

    def project_and_convolve(self, label, x, hd):
        projection = self.gemm(f"{label}_projection", x, self.b, self.h, hd)
        weights = self.external(f"w_{label}_short_conv", self.taps, hd)
        previous, next_state = self.state_pair(
            f"{label}_conv_state",
            self.b * (self.taps - 1),
            hd,
            "bf16",
        )
        output = self.temp(f"{label}_convolved", self.b, hd)
        self.add(
            f"{label}_short_conv",
            "kda_short_conv",
            [projection, previous, weights],
            [output, next_state],
            B=self.b,
            WIDTH=hd,
            TAPS=self.taps,
        )
        return output

    def attention(self, x):
        h, d = self.heads, self.width
        hd = h * d
        q, k, v = [self.project_and_convolve(tag, x, hd) for tag in ("q", "k", "v")]
        forget_in = self.gemm("forget_down", x, self.b, self.h, d)
        forget = self.gemm("forget_up", forget_in, self.b, d, hd)
        beta_in = self.gemm("beta_projection", x, self.b, self.h, h)
        a_log = self.external("decay_a_log", 1, h, "fp32")
        dt_bias = self.external("decay_dt_bias", 1, hd, "fp32")
        decay = self.temp("decay", self.b, hd, "fp32")
        beta = self.temp("beta", self.b, h, "fp32")
        self.add(
            "decay_gate",
            "kda_gate",
            [forget, beta_in, a_log, dt_bias],
            [decay, beta],
            B=self.b,
            HEADS=h,
            D=d,
        )
        previous, next_state = self.state_pair("matrix_state", self.b * hd, d, "fp32")
        recurrent = self.temp("recurrent_output", self.b, hd)
        self.add(
            "kda",
            "kda_recurrent",
            [q, k, v, decay, beta, previous],
            [recurrent, next_state],
            B=self.b,
            HEADS=h,
            D=d,
            NORMALIZE_QK=1,
        )
        gate_in = self.gemm("output_gate_down", x, self.b, self.h, d)
        gate = self.gemm("output_gate_up", gate_in, self.b, d, hd)
        weights = self.external("w_output_norm", 1, d)
        normalized = self.temp("gated_output", self.b, hd)
        self.add(
            "output_norm",
            "kda_output_norm",
            [recurrent, gate, weights],
            [normalized],
            B=self.b,
            HEADS=h,
            D=d,
            EPS=self.eps,
        )
        return self.gemm("attention_output", normalized, self.b, hd, self.h)


def forward_window(model, layers, requests, history, steps, sms, layout, router):
    config = model["linear_attn_config"]
    kda_layers, full_layers = set(config["kda_layers"]), set(config["full_attn_layers"])
    if kda_layers & full_layers or kda_layers | full_layers != set(
        range(1, model["num_hidden_layers"] + 1)
    ):
        raise ValueError("Kimi attention pattern must cover each layer exactly once")
    context = history + steps
    if not layers or not set(layers) <= kda_layers | full_layers:
        raise ValueError("Kimi forward window exceeds the checkpoint layer pattern")
    if context > model["max_position_embeddings"]:
        raise ValueError("Kimi context exceeds the checkpoint limit")

    p = decoder_program(model, "kimi_linear_decode", requests, context)
    p.parameter("DENSE_IDS", "index_list", [0])
    selection = SelectionHistory({"router": router})
    for step in range(steps):
        invocation = DecodeStep(step, history, steps)
        position = history + step
        positions = [position] * requests
        p.parameter(f"{invocation.prefix}POSITIONS", "index_list", positions)
        x = f"{invocation.prefix}hidden_input"
        p.tensor(x, requests, model["hidden_size"], external=True)
        for layer in layers:
            if layer in kda_layers:
                block = KdaBlock(p, model, layer, requests, sms, invocation)
                normed = block.norm("input_norm", x, block.h)
                attention_output = block.attention(normed)
            else:
                attention = {
                    "QUERIES": requests,
                    "CONTEXT": context,
                    "HQ": model["num_attention_heads"],
                    "KV_RANK": model["kv_lora_rank"],
                    "ROPE": model["qk_rope_head_dim"],
                    "QK_SCALE_DIM": model["qk_nope_head_dim"]
                    + model["qk_rope_head_dim"],
                    "ENTRY_BYTES": kv_entry_bytes(model, layout),
                    "TOPK": position + 1,
                    "S": 1,
                    "TILE": 32,
                    "STAGES": 2,
                }
                block = MlaBlock(
                    p,
                    model,
                    layer,
                    attention,
                    positions,
                    "HBM",
                    layout,
                    sms,
                    invocation,
                )
                normed = block.norm("input_norm", x, block.h)
                _, q, staged = block.project_mla(normed)
                unused_indices = block.name("dense_indices")
                p.tensor(unused_indices, requests, 1, "int32", external=True)
                attention_output = block.attend(
                    q, staged, unused_indices, "%DENSE_IDS", dense=True
                )
            y = block.residual("attention_residual", x, attention_output)
            ffn_in = block.norm("post_norm", y, block.h)
            if (
                layer <= model["first_k_dense_replace"]
                or (layer - 1) % model["moe_layer_freq"]
            ):
                ffn = block.dense_ffn("dense", ffn_in, model["intermediate_size"])
            else:
                assignments = [
                    selection.select(
                        SelectionQuery(
                            "router",
                            request,
                            step,
                            layer,
                            0,
                            0,
                            model["n_routed_experts"],
                            model["num_experts_per_tok"],
                        )
                    )
                    for request in range(requests)
                ]
                ffn = block.moe(ffn_in, assignments)
            x = block.residual("output", y, ffn)
    return p, x, selection.records


def forward_from_config(options, execution, inputs):
    options = fields(
        options, {"model", "first_layer", "sms", "layout"}, "software.parameters"
    )
    execution = fields(
        execution,
        {"phase", "layer_count", "batch_size", "initial_context_length", "steps"},
        "execution",
    )
    inputs = fields(inputs, {"expert_routing"}, "inputs")
    if execution.get("phase") != "decode":
        raise ValueError("Kimi forward requires execution.phase: decode")
    first, sms = options["first_layer"], options["sms"]
    count, requests, history, steps = (
        execution[key]
        for key in ("layer_count", "batch_size", "initial_context_length", "steps")
    )
    if any(
        type(n) is not int or n < 1
        for n in (first, sms, count, requests, history, steps)
    ):
        raise ValueError(
            "Kimi layer, request, context, step and SM counts must be positive"
        )
    layers = list(range(first, first + count))
    path = Path(options["model"])
    model = json.loads(path.read_text())
    router, trace_sha = selection_provider(inputs["expert_routing"])
    program, output, records = forward_window(
        model,
        layers,
        requests,
        history,
        steps,
        sms,
        options["layout"],
        router,
    )
    return (
        program.render(output),
        program.bindings(),
        program.roles,
        {
            "phase": "decode",
            "scope": "complete KDA and dense MLA forward layers",
            "model": model["model"],
            "model_source": model["config_source"],
            "model_sha256": sha256(path),
            "layers": layers,
            "positions": list(range(history, history + steps)),
            "requests": requests,
            "selection_records": records,
            "input_sha256": {"expert_routing": trace_sha} if trace_sha else {},
        },
    )
