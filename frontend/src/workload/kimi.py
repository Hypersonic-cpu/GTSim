"""Assemble a recurrent KDA timing window using projected-token inputs."""

from .program import Program


def recurrent_window(model, layers, requests, steps, sms):
    config = model["linear_attn_config"]
    heads, width = config["num_heads"], config["head_dim"]
    if not layers or sorted(set(layers)) != layers or set(layers) - set(config["kda_layers"]):
        raise ValueError("select ordered, one-based KDA layers from the checkpoint")
    if any(type(n) is not int or n < 1 for n in (requests, steps, sms)):
        raise ValueError("request, step and SM counts must be positive integers")
    program = Program("kimi_kda_recurrent")
    for step in range(steps):
        for request in range(requests):
            for layer in layers:
                state = f"r{request}_l{layer}"
                name = f"s{step}_{state}"
                previous = f"{state}_initial" if step == 0 else f"{state}_state{(step - 1) % 2}"
                next_state = f"{state}_state{step % 2}"
                program.tensor(previous, heads * width, width, "fp32", external=step == 0,
                               shared=step > 0, role="recurrent_state")
                program.tensor(next_state, heads * width, width, "fp32", shared=True,
                               role="recurrent_state")
                inputs = []
                for tag, columns, dtype in (
                    ("q", width, "bf16"), ("key", width, "bf16"), ("value", width, "bf16"),
                    ("gate", width, "fp32"), ("beta", 1, "fp32"),
                ):
                    tensor = f"{name}_{tag}"
                    program.tensor(tensor, heads, columns, dtype, external=True)
                    inputs.append(tensor)
                output = f"{name}_output"
                program.tensor(output, heads, width)
                program.launch(f"{name}_kda", "kda_recurrent", [*inputs, previous],
                               [output, next_state], HEADS=heads, D=width, NUM_SMS=sms)
    return program, output
