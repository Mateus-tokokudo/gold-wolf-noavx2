"""Analyse a bounded OLDWOLF_TOWN_PROBE series and/or existing TSV captures."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from town_draws import MARKER, MAIN, OTHER, frame, total


def dump(stage, number):
    path = stage / f"oldwolf-frame-dump-{number}.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    t0, t1 = [float(r["batch_at_ms"]) + float(r["from_ms"])
              for r in records if r["name"] == MARKER]
    batches = {}
    for r in records:
        batches[int(r["batch"])] = float(r["batch_at_ms"]), float(r["to_ms"])
    rows = frame(stage, number)
    spans = sorted(batches[b] for b in {r.batch for r in rows})
    gaps = [t - prev - length for (prev, length), (t, _) in zip(spans, spans[1:])]
    print(f"{number} elapsed {t1-t0:.4f} ms, row sum {total(rows)/1e6:.4f} ms,"
          f" gaps {len(gaps)} min {min(gaps):.3f} median {median(gaps):.3f} ms")
    rows.sort(key=lambda r: (batches[r.batch][0], r.index))
    seen, executed = {}, {}
    position = 0
    samples = defaultdict(list)
    matched = defaultdict(lambda: ([], []))
    switches = defaultdict(lambda: ([], []))
    for i, r in enumerate(rows):
        if not r.state or not r.vs or r.kind not in ("mesh", "draw"):
            continue
        ps = r.pair[-1]
        if (r.graphics and r.scope.startswith("1280x720 ") and r.colors in (MAIN, OTHER)
                and r.out < 1000 and 0 < r.ps < 100):
            samples["all"].append(r)
            if 0 < i < len(rows) - 1 and all(
                q.batch == r.batch and q.scope == r.scope and q.state
                for q in (rows[i-1], rows[i+1])
            ):
                samples["interior"].append(r)
                key = r.batch, r.name, r.pipeline, r.state
                distant = int(position - executed.get(ps, -10) > 5)
                matched[key][distant].append(r.ns / 1000)
                if rows[i-1].state == r.state:
                    samples["interior same text"].append(r)
                    if rows[i-1].name != r.name:
                        switches[key][distant].append(r.ns / 1000)
            if position - executed.get(ps, -10) <= 5:
                group = "recent PS work"
            elif position - seen.get(ps, -10) <= 5:
                group = "recent PS, zero work"
            else:
                group = "other"
            samples[group].append(r)
        seen[ps] = position
        if r.ps:
            executed[ps] = position
        position += 1
    for key, group in samples.items():
        print(f"  {key:22} {len(group):3} rows {total(group)/1e6:.4f} ms "
              f"mean {total(group)/len(group)/1000:.2f} us PS {total(group,'ps')}")
    for label, groups in (("within batch/program/id/state", matched),
                          ("also same state text and preceding program different", switches)):
        pairs = [(mean(a), mean(b)) for a, b in groups.values() if a and b]
        if pairs:
            print(f"  {label}: n={len(pairs)}, "
                  f"recent {mean(x for x,y in pairs):.2f} vs other {mean(y for x,y in pairs):.2f} us, "
                  f"recent faster {sum(x < y for x,y in pairs)}")


def parse(log, dump_id):
    series = defaultdict(list)
    rows = []
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if "oldwolf town " not in line:
                continue
            fields = dict(re.findall(r"(\w+)=([^\s\]]+)", line))
            if fields.get("dump") != str(dump_id):
                continue
            if "town missing" in line:
                raise ValueError("Query results missing. Repeat the series.")
            if "town armed" in line:
                if series:
                    raise ValueError("Dump id reused. Select a single series.")
                continue
            if "town scope" not in line and "town row" not in line:
                continue
            slot, mode = int(fields["slot"]), int(fields["mode"])
            expected = slot // 8 % 3 if 2 <= slot % 8 <= 5 else 3
            if not 0 <= slot < 48 or mode != expected:
                raise ValueError("Unexpected probe schedule")
            if "town scope" in line:
                # Multiple submissions can share a present number. Match by
                # attachment set and first pair, taking a median per slot.
                key = (fields["fmt"], line.split("first=[")[1].split("]")[0])
                series[key, slot].append(fields)
            else:
                rows.append(fields)
    if not series:
        raise ValueError("No scope records for this dump")
    return series, rows


def compare(series):
    # Only compare signatures present in all eight slots of a block.
    keys = sorted({key for key, slot in series})
    complete = True
    for start in range(0, 48, 8):
        control = ("bare", "stamps", "stats")[start // 8 % 3]
        print(f"round {1 + start//24}, both minus {control}")
        for fmt in ("83", "37"):
            sums = [0.0] * 8
            matched = excluded = 0
            for key in keys:
                if key[0] != fmt:
                    continue
                groups = [series.get((key, start+i), []) for i in range(8)]
                if not any(groups):
                    continue
                if not all(groups):
                    excluded += 1
                    continue
                def values(field):
                    return [median(int(r[field]) for r in group) for group in groups]
                # Decline large workload changes instead of assigning them to queries.
                if any(max(x) > 1.15 * min(x) for x in (values("draws"), values("runs"))):
                    excluded += 1
                    continue
                matched += 1
                sums = [a + b/1e6 for a, b in zip(sums, values("ns"))]
            if not matched:
                print(f"  c{fmt} insufficient matched scopes")
                complete = False
                continue
            a = median(sums[:2] + sums[6:])
            b = median(sums[2:6])
            print(f"  c{fmt} matched {matched}, excluded {excluded}, "
                  f"both {a:.4f} ms control {b:.4f} ms delta {a-b:+.4f} ms")
    if not complete:
        print("Incomplete coverage. Do not infer a whole-pass delta.")


def detail(rows):
    groups, controls, activity = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        if r["mode"] == "1":
            controls[int(r["slot"]), r["fmt"], r["vs"], r["ps"], r["i"], r["n"]].append(r)
        if r["mode"] == "3" and 0 < int(r["pixels"]) < 100:
            groups[r["bind"], r["state"], r["push"]].append(r)
            activity[r["fmt"], r.get("recent", "?")].append(int(r["ns"])/1000)
    print("Small rows with both probes, sampled slots only")
    for (fmt, recent), times in sorted(activity.items()):
        print(f"  c{fmt} recent PS={recent} n={len(times)} mean {mean(times):.2f} us")
    pairs = []
    for key, group in sorted(groups.items()):
        times = [int(r["ns"])/1000 for r in group]
        print(f"  bind/state/push {key}: n={len(group)} median {median(times):.2f} us")
        for r in group:
            hits = controls.get((int(r["slot"])+2, r["fmt"], r["vs"], r["ps"], r["i"], r["n"]), [])
            if len(hits) == 1:
                pairs.append((int(r["ns"]), int(hits[0]["ns"])))
    if pairs:
        print(f"  same index/program/count matches to stamps-only n={len(pairs)} "
              f"median both {median(a for a,b in pairs)/1000:.2f} us "
              f"stamps {median(b for a,b in pairs)/1000:.2f} us (pixels unknown there)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=[493, 494])
    parser.add_argument("--log", type=Path)
    parser.add_argument("--dump", type=int)
    args = parser.parse_args()
    if not args.root and not args.log:
        parser.error("Supply --root or --log and --dump")
    if args.root:
        for number in args.frames:
            dump(args.root / ".ow-shrink-stage", number)
    if args.log:
        if args.dump is None:
            parser.error("Supply --dump with --log")
        captures, samples = parse(args.log, args.dump)
        compare(captures)
        detail(samples)
