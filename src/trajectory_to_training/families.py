"""One partition for fine-tuning completions and both sides of preference pairs."""

from __future__ import annotations

from hashlib import sha256


def families(rows: list[dict], key: str = "task_id") -> dict[str, str]:
    """Join transitive matches. Prefer a declared family as the stable component name."""
    parent: dict[str, str] = {}
    owners: dict[tuple[str, str], str] = {}
    declared = {r["task_family"] for r in rows if r.get("task_family") and r["task_family"] != r["task_id"]}

    def root(task: str) -> str:
        while task != parent[task]:
            parent[task] = parent[parent[task]]
            task = parent[task]
        return task

    def link(task: str, other: str) -> None:
        parent.setdefault(other, other)
        a, b = root(task), root(other)
        if (a not in declared, a) > (b not in declared, b):
            a, b = b, a
        parent[b] = a

    for row in rows:
        task = row["task_id"]
        parent.setdefault(task, task)
        if row.get("task_family"):
            link(task, row["task_family"])
        if key != "task_id":
            link(task, owners.setdefault(("key", str(row[key])), task))
        if row.get("prompt"):
            prompt = " ".join(row["prompt"][0]["content"].casefold().split())
            link(task, owners.setdefault(("prompt", prompt), task))
        for template in row.get("template_ids", ()):
            link(task, owners.setdefault(("code", template), task))
    return {row["task_id"]: root(row["task_id"]) for row in rows}


def validation_tasks(rows: list[dict], groups: dict[str, str], fraction: float, seed: int = 42) -> set[str]:
    """Hash families independently, repairing empty sides for small batches."""
    if not 0 <= fraction < 1:
        raise ValueError("--val must be in [0, 1)")
    if not fraction:
        return set()
    sft = {groups[r["task_id"]] for r in rows if "chosen" not in r}
    pairs = {groups[r["task_id"]] for r in rows if "chosen" in r}
    scores = {g: int(sha256(f"{seed}:{g}".encode()).hexdigest(), 16) for g in sft | pairs}
    val: set[str] = set()

    # Decide shared families first. Never move one to repair a single format.
    # If the target is at most one family, hold out exactly one by hash rank.
    shared = sft & pairs
    for pool, movable in ((shared, shared), (sft, sft - shared), (pairs, pairs - shared)):
        if len(pool) < 2 or not movable:
            continue
        if len(pool) * fraction > 1:
            val.update(g for g in movable if scores[g] < fraction * 2**256)
        if pool <= val:
            val.remove(max(movable, key=scores.__getitem__))
        if pool.isdisjoint(val):
            val.add(min(movable, key=scores.__getitem__))
    return {task for task, group in groups.items() if group in val}
