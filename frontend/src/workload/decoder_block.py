"""Shared projection, pre-norm, dense FFN and grouped-MoE builders."""

from .gemm import emit_gemm


class DecoderBlock:
    def __init__(
        self, program, model, layer, batch_size, sms, *, prefix="", persistent=False
    ):
        self.p = program
        self.model = model
        self.layer = layer
        self.b = batch_size
        self.sms = sms
        self.h = model["hidden_size"]
        self.eps = model["rms_norm_eps"]
        self.prefix = prefix
        self.persistent = persistent

    def name(self, label):
        return f"{self.prefix}l{self.layer}_{label}"

    def parameter_name(self, label):
        return f"{self.prefix}L{self.layer}_{label}"

    def state_name(self, label):
        return f"l{self.layer}_{label}" if self.persistent else self.name(label)

    def add(self, label, op, inputs, outputs, **attrs):
        self.p.launch(self.name(label), op, inputs, outputs, NUM_SMS=self.sms, **attrs)

    def temp(self, label, rows, cols, dtype="bf16", role="activations"):
        name = self.name(label)
        self.p.tensor(name, rows, cols, dtype=dtype, role=role)
        return name

    def external(self, label, rows, cols, dtype="bf16", tier="HBM", role="weights"):
        name = self.state_name(label)
        self.p.tensor(
            name,
            rows,
            cols,
            dtype=dtype,
            tier=tier,
            external=True,
            role=role,
            shared=self.persistent,
        )
        return name

    def gemm(self, label, x, rows, k, n):
        output = self.temp(label, rows, n)
        w = self.external(f"w_{label}", k, n)
        key = ("bf16", self.sms, rows, n, k)
        self.p.gemm_shapes[self.name(label)] = key
        if schedule := self.p.gemm_schedules.get(key):
            emit_gemm(self.p, self.name(label), x, w, output, rows, n, k, self.sms, schedule)
        else:
            implementation = "small_m_gemm_32_flow" if n % 64 else None
            self.add(
                label, "small_m_gemm", [x, w], [output],
                implementation=implementation, M=rows, K=k, N=n,
            )
        return output

    def grouped(self, label, x, rows, k, n, experts, ids, amap, cmap, arows):
        output = self.temp(label, rows, n)
        w = self.external(f"w_{label}", experts * k, n)
        self.add(
            label,
            "grouped_gemm",
            [x, w],
            [output],
            M=rows,
            K=k,
            N=n,
            E=experts,
            IDS=ids,
            A_MAP=amap,
            C_MAP=cmap,
            A_ROWS=arows,
        )
        return output

    def norm(self, label, x, width, layernorm=False):
        output = self.temp(label, self.b, width)
        weights = [self.external(f"w_{label}", 1, width)]
        if layernorm:
            weights.append(self.external(f"b_{label}", 1, width))
        self.add(
            label,
            "layernorm" if layernorm else "rmsnorm",
            [x, *weights],
            [output],
            ROWS=self.b,
            WIDTH=width,
            EPS=self.eps,
        )
        return output

    def residual(self, label, x, y):
        output = self.temp(label, self.b, self.h)
        self.add(label, "residual_add", [x, y], [output], ROWS=self.b, WIDTH=self.h)
        return output

    def swiglu(self, label, x, rows, width):
        out = self.temp(label, rows, width)
        self.add(label, "swiglu", [x], [out], ROWS=rows, WIDTH=width)
        return out

    def dense_ffn(self, label, x, width):
        gate = self.gemm(f"{label}_gate_up", x, self.b, self.h, 2 * width)
        active = self.swiglu(f"{label}_swiglu", gate, self.b, width)
        return self.gemm(f"{label}_down", active, self.b, width, self.h)

    def moe(self, x, assignments):
        experts = self.model["n_routed_experts"]
        topk = self.model["num_experts_per_tok"]
        width = self.model["moe_intermediate_size"]
        rows = self.b * topk
        labels = [expert for row in assignments for expert in map(int, row)]
        ids = self.p.parameter(self.parameter_name("ROUTE_IDS"), "index_list", labels)
        logits = self.gemm("router_logits", x, self.b, self.h, experts)
        correct = self.external("router_correction", 1, experts, "fp32")
        selected = self.temp("expert_ids", self.b, topk, "int32")
        probabilities = self.temp("expert_probs", self.b, topk)
        self.add(
            "router",
            "sigmoid_router_topk",
            [logits, correct],
            [selected, probabilities],
            B=self.b,
            E=experts,
            TK=topk,
            ROUTED_SCALE=self.model["routed_scaling_factor"],
            GROUPS=self.model.get("n_group", 1),
            GROUP_TOPK=self.model.get("topk_group", 1),
        )
        counts = self.temp("expert_counts", 1, experts, "int32")
        offsets = self.temp("expert_offsets", 1, experts + 1, "int32")
        self.add(
            "expert_histogram",
            "expert_histogram",
            [selected],
            [counts, offsets],
            B=self.b,
            E=experts,
            TK=topk,
        )
        act = self.temp("sorted_inputs", rows, self.h)
        expert_slots = self.temp("expert_slots", rows, 3, "int32")
        sorted_probs = self.temp("sorted_probs", rows, 1)
        self.add(
            "expert_gather",
            "expert_gather",
            [x, selected, probabilities, offsets],
            [act, expert_slots, sorted_probs],
            B=self.b,
            H=self.h,
            E=experts,
            TK=topk,
            IDS=ids,
        )
        order = sorted(range(rows), key=labels.__getitem__)
        inverse = [0] * rows
        for r, slot in enumerate(order):
            inverse[slot] = r
        amap = cmap = self.p.parameter(
            self.parameter_name("SORT_MAP"), "index_list", inverse
        )
        gate = self.grouped(
            "experts_gate_up",
            act,
            rows,
            self.h,
            2 * width,
            experts,
            ids,
            amap,
            cmap,
            rows,
        )
        active = self.swiglu("experts_swiglu", gate, rows, width)
        out = self.grouped(
            "experts_down", active, rows, width, self.h, experts, ids, cmap, cmap, rows
        )
        weighted = self.temp("weighted", self.b, self.h)
        self.add(
            "expert_combine",
            "weighted_grouped",
            [out, probabilities, expert_slots],
            [weighted],
            B=self.b,
            H=self.h,
            TK=topk,
            IDS=ids,
        )
        shared_experts = self.model.get("n_shared_experts", 0)
        if not shared_experts:
            return weighted
        shared = self.dense_ffn("shared", x, width * shared_experts)
        return self.residual("ffn_combined", weighted, shared)
