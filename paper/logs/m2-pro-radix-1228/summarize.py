"""Audit JSONL receipts, with equal weighting per capture and row count."""
from pathlib import Path
import json
from statistics import median

root = Path(__file__).resolve().parent


def read(name):
    return [json.loads(line) for line in (root / (name + ".jsonl")).read_text().splitlines()]


def key(x):
    return (x["keys"], x["rows"])


def saving(x):
    a, b = [median(x["trials_us"][mode]) for mode in ("stock", "split")]
    return 100 * (1 - b / a)


def p90(x, mode):
    trials = sorted(x["trials_us"][mode])
    return trials[len(trials)*9//10 - 1]


def validate(x, pairs):
    assert x["device"] == "Apple M2 Pro" and x["mlx"] == "0.33.0"
    assert x["exact"] and x["pairs"] == pairs
    for mode in ("stock", "split"):
        trials = x["trials_us"][mode]
        assert len(trials) == pairs and min(trials) > 0
        assert abs(median(trials) - x["median_us"][mode]) < .001


expected = {(w, r) for w in (131200, 196736, 262272) for r in (1, 2, 4, 8, 9, 16)}
expected.add((196693, 16))
dispatch = read("dispatch")
for part in ("select", "indexer"):
    checks = [x for x in dispatch if x["part"] == part]
    assert len(checks) == 19 and {key(x) for x in checks} == expected
    assert all(x["packed"] == 1 and x["equal_bf16"] == x["width"]*x["rows"]
               and x["equal_ids"] == x["rows"]*512 for x in checks)
    print(part, "BF16 scores", sum(x["equal_bf16"] for x in checks),
          "ordered ID positions", sum(x["equal_ids"] for x in checks))
assert [(x["width"], x["packed"]) for x in dispatch if x["part"] == "visibility"] == [
    (131071, 0), (131072, 1), (131073, 1)]
fp4 = [x for x in dispatch if x["part"] == "fp4"]
assert len(fp4) == 19 and sum(x["packed"] for x in fp4) == 9
for x in fp4:
    assert x["last_id"] == (511 if x["at_511"] > x["at_slot"] else x["slot"])
edge = read("edge")
assert len(edge) == 64 and {key_["width"] for key_ in edge} == {131072, 131073, 196609, 262272}
assert len({(x["width"],x["rows"]) for x in edge}) == 64
assert all(x["exact"] and x["checked"] == x["rows"]*512 for x in edge)
print("independent sort", sum(x["checked"] for x in edge), "positions per mode")
for run in ("forward","reverse"):
    records=read(run)
    assert len(records) == 38
    for part in ("select", "indexer"):
        data=[x for x in records if x["part"]==part]
        assert {key(x) for x in data} == expected
        for x in data:
            validate(x,20)
        reductions=[saving(x) for x in data]
        peak=[x["peak_extra_bytes"]["split"]-x["peak_extra_bytes"]["stock"] for x in data]
        print(run, part, "median %", round(median(reductions),2), "faster",sum(v>0 for v in reductions),
              "peak byte delta min/max", min(peak), max(peak),
              "slower p90s",sum(p90(x,"split")>p90(x,"stock") for x in data))
        for x in data:
            if saving(x) <= 0:
                print("regression", key(x), x["median_us"], round(saving(x),2))
        for i in [0,1]:
            matched = [median([100*(1-b/a) for a,b in zip(
                x["trials_us"]["stock"][i::2],x["trials_us"]["split"][i::2])]) for x in data]
            print(("AB","BA")[i], "median paired %",round(median(matched),2))
for n in [1,2,3]:
    again=read("repeat"+str(n))
    assert len(again)==6 and {x["keys"] for x in again} == {131200, 196736, 262272}
    for x in again:
        validate(x,50)
        assert x["rows"]==8
    print("repeat", n, {x["keys"]:round(saving(x),2) for x in again if x["part"]=="indexer"})
