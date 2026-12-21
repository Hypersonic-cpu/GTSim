"""Assembly of ordered workload programs and logical tensor roles."""


class Program:
    def __init__(self, name, gemm_schedules=None):
        self.name = name
        self.parameters = {}
        self.tensors = {}
        self.roles = {}
        self.launches = []
        self.gemm_schedules = gemm_schedules or {}
        self.gemm_shapes = {}
        self.attention_work_items = {}

    def parameter(self, name, dtype, value):
        self.parameters[name] = (dtype, value)
        return "%" + name

    def tensor(self, name, rows, cols, dtype="bf16", tier="HBM", external=False,
               role="activations", shared=False):
        qualifiers = " external readonly" if external else ""
        definition = (
            f"  prog.tensor @{name} : tensor<{rows}x{cols}x{dtype}>"
            f" storage<{tier}>{qualifiers}"
        )
        if name in self.tensors and (
            not shared or self.tensors[name] != definition or self.roles[name] != role
        ):
            raise ValueError(f"Duplicate or inconsistent tensor: {name}")
        self.tensors[name] = definition
        self.roles[name] = role

    def launch(self, name, op, inputs, outputs, implementation=None, **attrs):
        out = ", ".join([*("%" + tensor for tensor in outputs), f"!{name}_done"])
        ins = ", ".join("@" + tensor for tensor in inputs)
        outs = ", ".join("@" + tensor for tensor in outputs)
        attrs = ", ".join(f"{key}={value}" for key, value in attrs.items())
        implementation = implementation or f"{op}_flow"
        self.launches.append(
            f"    {out} = prog.launch @{name}\n"
            f"        implementation<@{implementation}>\n"
            f"        inputs[{ins}] outputs[{outs}]\n"
            f"        attrs{{{attrs}}}"
        )

    def render(self, output):
        last = self.launches[-1].split(" = ", 1)[0].rsplit("!", 1)[1]
        return "\n".join([
            f"prog.program @{self.name} {{", "  static.let %TARGET = 'sm90'",
            *(f"  static.param %{name} : {dtype}"
              for name, (dtype, _) in self.parameters.items()),
            *self.tensors.values(), "  prog.stream @compute ordered {",
            *self.launches, "  }", f"  prog.return @{output} after[!{last}]", "}", "",
        ])

    def bindings(self):
        return {name: value for name, (_, value) in self.parameters.items()}
