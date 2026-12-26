from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class GemmSchedule:
    bm: int
    bn: int
    bk: int
    split_k: int = 1

    def supports(self, n, k):
        if any(type(v) is not int or v < 1 for v in (self.bm, self.bn, self.bk, self.split_k)):
            return False
        if n % 32 or k % (self.bk * self.split_k):
            return False
        warps = 8 if self.bn % 128 == 0 else 4
        shared = 4 * self.bk * (self.bm + self.bn)
        shared += self.bm * self.bn * (4 if self.split_k > 1 else 2)
        return (
            self.bm in range(64, 257, 64)
            and self.bn in range(64, 257, 64)
            and self.bk in range(16, 257, 16)
            and self.split_k <= 256
            and shared <= 227 * 1024
            and 32 + self.bm * self.bn // (warps * 32) <= 255
        )


def profile_key(architecture, memory):
    return {
        "architecture_sha256": sha256(architecture.read_bytes()).hexdigest(),
        "memory_sha256": sha256(memory.read_bytes()).hexdigest(),
    }


def load_schedules(path, architecture, memory, *, verify_profile=True):
    table = json.loads(path.read_text())
    if table["version"] != 1 or (
        verify_profile and table["profile"] != profile_key(architecture, memory)
    ):
        raise ValueError("GEMM tuning table version or hardware/memory profile mismatch")
    schedules = {}
    for entry in table["entries"]:
        m, n, k = entry["m"], entry["n"], entry["k"]
        key = (entry["dtype"], entry["sms"], m, n, k)
        schedule = GemmSchedule(**entry["schedule"])
        if (
            any(type(v) is not int or v < 1 for v in key[1:])
            or key[0] != "bf16"
            or key in schedules
            or not schedule.supports(n, k)
        ):
            raise ValueError(f"invalid or duplicate GEMM tuning entry {key}")
        schedules[key] = schedule
    return schedules


def emit_gemm(program, name, lhs, rhs, output, m, n, k, sms, schedule, *, dtype="bf16"):
    shape = dict(M=m, N=n, K=k, NUM_SMS=sms)
    split = schedule.split_k
    target = output
    if split > 1:
        target = f"{name}_partial"
        program.tensor(target, m * split, n, "fp32")
    program.launch(
        name, "gemm_persistent", [lhs, rhs], [target], **shape,
        BM=schedule.bm, BN=schedule.bn, BK=schedule.bk, SPLIT_K=split,
        INPUT_DTYPE=json.dumps(dtype), TASK_ORDER="[]",
    )
    if split > 1:
        program.launch(
            f"{name}_reduce", "gemm_split_reduce", [target], [output],
            M=m, N=n, NUM_SMS=sms, SPLIT_K=split, OUTPUT_DTYPE=json.dumps(dtype),
        )
