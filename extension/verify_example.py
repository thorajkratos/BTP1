"""Reproduce and independently verify the five-user presentation example."""
import json
from fractions import Fraction
from math import isclose
from pathlib import Path

from layered_buff_lru import Batch, schedule, validate
from validate_group_layered_buff import replay

def example():
    data = json.loads((Path(__file__).parent / "examples" / "five_users.json").read_text())
    batch = Batch(data)
    plan = schedule(batch)
    validate(batch, plan)
    replay(data, batch, plan)
    assert plan["levels"] == [1, 1, 0, 1, 2]
    assert plan["stall"] == 0
    assert plan["traffic"] == 8
    assert isclose(plan["score"], 2.0849066497880004, abs_tol=1e-12)
    assert Fraction(plan["bh"][-1][-1], batch.scale) == 2
    assert Fraction(plan["dl"][-1][-1], batch.scale) == Fraction(17, 4)
    def seconds(entries):
        return [[a, b, float(Fraction(start, batch.scale)), float(Fraction(end, batch.scale))]
                for a, b, start, end in entries]
    return {
        "selected_layer_indices": plan["levels"],
        "total_stall_seconds": plan["stall"],
        "backhaul_mbit": plan["traffic"],
        "objective": plan["score"],
        "backhaul_schedule_seconds": seconds(plan["bh"]),
        "wireless_schedule_seconds": seconds(plan["dl"]),
    }

if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
