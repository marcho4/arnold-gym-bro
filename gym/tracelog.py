"""Turns span log lines from stdin into a report: slow steps and slow traces.

docker compose logs bot --no-log-prefix | docker compose exec -T bot python -m gym.tracelog
"""

import argparse
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

LINE = re.compile(
    r"trace=(?P<trace>\w+) span id=(?P<id>\d+) parent=(?P<parent>\d+) name=(?P<name>\S+) "
    r"start_ms=(?P<start>\d+) ms=(?P<ms>\d+) status=(?P<status>\S+)(?P<attrs>.*)"
)
BAR = 30


@dataclass
class SpanLine:
    id: int
    parent: int
    name: str
    start: int
    ms: int
    status: str
    attrs: str
    self_ms: int = 0

    @property
    def end(self) -> int:
        return self.start + self.ms


Trace = list[SpanLine]


def parse(lines: Iterable[str]) -> dict[str, Trace]:
    """Finished traces by ID, in log order. The root span is logged last."""
    traces: dict[str, Trace] = defaultdict(list)
    for line in lines:
        if found := LINE.search(line):
            traces[found["trace"]].append(SpanLine(
                int(found["id"]), int(found["parent"]), found["name"], int(found["start"]),
                int(found["ms"]), found["status"], found["attrs"].strip(),
            ))
    finished = {key: spans for key, spans in traces.items() if any(s.parent == 0 for s in spans)}
    for spans in finished.values():
        for item in spans:
            item.self_ms = _self_ms(item, [s for s in spans if s.parent == item.id])
    return finished


def _self_ms(item: SpanLine, children: Trace) -> int:
    """Time not covered by any child; parallel children are counted once."""
    covered, reached = 0, item.start
    for child in sorted(children, key=lambda s: s.start):
        end = min(child.end, item.end)
        covered += max(0, end - max(child.start, reached))
        reached = max(reached, end)
    return max(0, item.ms - covered)


def root(spans: Trace) -> SpanLine:
    return next(s for s in spans if s.parent == 0)


def _percentile(values: list[int], share: float) -> int:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * share)]


def summary(traces: Iterable[Trace]) -> str:
    groups: dict[str, Trace] = defaultdict(list)
    for spans in traces:
        for item in spans:
            groups[item.name].append(item)
    rows = [f"{'step':<24}{'count':>7}{'p50':>8}{'p95':>8}{'max':>8}{'self p50':>10}{'self sum':>10}"]
    for name, items in sorted(groups.items(), key=lambda g: -sum(s.self_ms for s in g[1])):
        ms, own = [s.ms for s in items], [s.self_ms for s in items]
        rows.append(
            f"{name:<24}{len(items):>7}{_percentile(ms, 0.5):>8}{_percentile(ms, 0.95):>8}"
            f"{max(ms):>8}{_percentile(own, 0.5):>10}{sum(own):>10}"
        )
    return "\n".join(rows)


def tree(trace_id: str, spans: Trace) -> str:
    top = root(spans)
    known = {s.id for s in spans}
    scale = BAR / max(1, max(s.end for s in spans))
    rows = [f"trace {trace_id}  {top.ms} ms"]

    def add(item: SpanLine, depth: int) -> None:
        left = min(BAR - 1, int(item.start * scale))
        bar = " " * left + "█" * max(1, min(BAR - left, round(item.ms * scale)))
        status = "" if item.status == "ok" else f"!{item.status} "
        rows.append(
            f"{item.start:>7} {item.ms:>7} |{bar:<{BAR}}| "
            f"{'  ' * depth}{item.name} {status}{item.attrs}".rstrip()
        )
        for child in sorted((s for s in spans if s.parent == item.id), key=lambda s: s.start):
            add(child, depth + 1)

    add(top, 0)
    for orphan in spans:  # the parent's line is missing from this piece of the log
        if orphan.parent and orphan.parent not in known:
            add(orphan, 1)
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report on span lines read from stdin.")
    parser.add_argument("--trace", help="show only this trace")
    parser.add_argument("--slowest", type=int, default=3, help="how many slow traces to show")
    args = parser.parse_args()
    traces = parse(sys.stdin)
    if args.trace:
        if args.trace not in traces:
            raise SystemExit(f"No finished trace {args.trace} in the input.")
        print(tree(args.trace, traces[args.trace]))
        return
    if not traces:
        raise SystemExit("No finished traces in the input.")
    print(f"{len(traces)} traces, times in ms\n\n{summary(traces.values())}")
    # Program generation takes minutes by design and would hide the slow messages.
    updates = [(key, spans) for key, spans in traces.items() if root(spans).name == "update"]
    for key, spans in sorted(updates, key=lambda t: -root(t[1]).ms)[:args.slowest]:
        print("\n" + tree(key, spans))


if __name__ == "__main__":
    main()
