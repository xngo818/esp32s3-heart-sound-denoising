"""Check the archived report tables with Python's standard library.

No hardware access, patient waveforms, network calls or inference are needed.
This checks internal consistency, not whether a new experiment was performed.
"""
from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(DictReader(handle))


def match(actual, expected, name, tolerance=1e-7):
    require(isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance),
            f"{name}: computed {actual}, expected {expected}")


def check_snapshot():
    files = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        require(name not in files and ROOT in path.resolve().parents, name)
        require(sha256(path.read_bytes()).hexdigest() == digest, name)
        files[name] = digest
    require("pcg_e082/main/main.cc" in files and "pcg_d02/train.py" in files,
            "Missing firmware or training entry")
    print(f"Snapshot: {len(files)} files match SHA256SUMS")


def check_host():
    rows = read("pcg_d05/results/test_summary.csv")
    require(len(rows) == 63, "Expected nine methods and seven conditions")
    means = {r["method"]: r for r in read("results/six_noise_means.csv")
             if r["scope"] == "frozen"}
    noises = {"tone10", "hum", "mixed", "white", "pink", "bursts"}
    for method, target in means.items():
        group = [r for r in rows if r["method"] == method and r["noise"] != "none"]
        require(len(group) == 6 and {r["noise"] for r in group} == noises, method)
        for r in group:
            require((int(r["positive"]), int(r["absent"])) == (9, 70), "visit counts")
            ba = 50 * (int(r["tp"]) / 9 + 1 - int(r["fp"]) / 70)
            match(ba, r["balanced"], method + " balanced accuracy")
        for name, source in (("gain_db", "gain_db"), ("balanced", "balanced"),
                             ("accuracy", "accuracy"), ("sensitivity", "tpr"), ("fpr", "fpr")):
            match(mean(float(r[source]) for r in group), target[name], method + " " + name)
    for item in read("results/precision.csv"):
        model = item["method"]
        folder = "pcg_d05" if model == "fp16w" else "pcg_d02"
        model_path = ROOT / folder / "results" / f"mask_{model}.tflite"
        match(model_path.stat().st_size, item["bytes"], model + " size")
        match(means[model]["gain_db"], item["gain_db"], model + " gain")
        match(means[model]["balanced"], item["balanced"], model + " balanced accuracy")
    diff = float(means["int8"]["gain_db"]) - float(means["wiener"]["gain_db"])
    print(f"Host: INT8 gain minus Wiener gain = {diff:.2f} dB across six noises")


def check_timing():
    timing = read("results/timing.csv")
    groups = {(int(r["offset_ms"]), int(r["block_ms"])): r for r in timing}
    require(len(groups) == len(timing) == 6, "Timing rows")
    cutoffs = read("results/cutoff_summary.csv")
    require(sorted(int(r["offset_ms"]) for r in cutoffs) == [0, 400, 2000], "Offsets")
    for item in cutoffs:
        off = int(item["offset_ms"])
        short, long = groups[off, 250], groups[off, 800]
        for col in ("rq1_saved_ms", "rq2_saved_ms"):
            match(short[col], long[col], col)
            require(float(short[col]) > 0, col)
        require(float(short["median_ms"]) < float(long["median_ms"]), "Median order")
        for col, key in (("timely_tp", "extra_hits_by_2p5s"), ("early_fp", "extra_fp_by_2p5s"),
                         ("fp_by3", "extra_fp_by_3s")):
            match(int(short[col]) - int(long[col]), item[key], key)
        require(int(long["timeout"]) == int(short["timeout"]) == 0, "Timeouts")
    print("Timing: three offset pairs and both alert deadlines agree")


def check_power():
    points = defaultdict(list)
    for r in read("results/readings.csv"):
        points[int(r["window"])].append((float(r["elapsed_s"]), float(r["power_W"])))
    require(set(points) == set(range(1, 8)), "Expected seven power windows")
    modes = read("pcg_power/measurement/comparison.csv")
    powers = {}
    require([r["mode"] for r in modes] ==
            ["idle", "replay", "butter", "cheby1", "ellip", "wiener", "int8"], "Mode order")
    for index, row in enumerate(modes, start=1):
        name = row["mode"]
        data = points[index]
        require(len(data) == int(row["points"]), name + " frame count")
        area = 0.0
        for (t0, p0), (t1, p1) in zip(data, data[1:]):
            require(3 <= t0 < t1 <= float(row["board_s"]) - 3 and min(p0, p1) > 0, name)
            area += (p0 + p1) * (t1 - t0) / 2
        power = 1000 * area / (data[-1][0] - data[0][0])
        match(power, row["estimated_mean_mW"], name, 0.000051)
        if int(row["cycles"]):
            energy = power * float(row["board_s"]) / int(row["cycles"])
            match(energy, row["estimated_mJ_per_clip"], name + " energy", 0.000051)
        powers[name] = power
    board = read("results/board_power.csv")
    require(len(board) == 5 and {r["input_crc"] for r in board} == {"f83b4101"}, "Replay")
    for row in board:
        match(powers[row["method"]], row["e07_est_board_mW"], row["method"], 1e-6)
    count = sum(len(v) for v in points.values())
    print(f"Power: {count:,} readings, INT8 minus Wiener = {powers['int8']-powers['wiener']:.1f} mW")


if __name__ == "__main__":
    check_snapshot()
    check_host()
    check_timing()
    check_power()
