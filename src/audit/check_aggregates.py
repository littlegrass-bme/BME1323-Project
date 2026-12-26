"""Verify packaged tables without images, model weights or third-party Python packages."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "outputs").is_dir() else HERE.parents[1]
OUT = ROOT / "outputs"
REV = OUT / "reviewed/fairness"
FAIR = OUT / "fairness/tables"


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(where, index):
    file, = where.glob(f"Ext_Table{index}_*.csv")
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def match(a, b, tol=2e-12):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol):
        raise ValueError(f"Value mismatch {a!r}, expected {b!r}")


def holm(raw):
    result = {}
    prior = 0
    for i, key in enumerate(sorted(raw, key=raw.get)):
        prior = max(prior, min(1, (len(raw) - i) * raw[key]))
        result[key] = prior
    return result


def benchmark():
    all_ops = get(REV / "ext_multithreshold_results.json")
    count, families = 0, 0
    for ds, idx, groups, label, gap in [
        ("ddi", 1, ("12","34","56"), "Sens", "d_sens"),
        ("pad", 2, ("<50","50-64",">=65"), "Spec", "d_spec"),
    ]:
        main = get(OUT / ("ddi/tables/stats_results.json" if ds=="ddi" else "pad/tables/pad_stats_results.json"))
        tab = {(v["Operating_Point"], v["Model"]):v for v in rows(REV, idx)}
        ops = all_ops[ds]["operating_points"]
        if len(tab) != 36 or len(ops) != 6:
            raise ValueError("Incomplete threshold grid")
        for op, data in ops.items():
            models = data["models"]
            if set(models) != {"M1","M2","M3a","M3b","M4a","M4b"}:
                raise ValueError("Missing model")
            for model, v in models.items():
                line = tab[op, model]
                metrics, group = v["overall"], v["groups"]
                for source, col in [("sens","Sens"),("spec","Spec"),("acc","Acc"),("bacc","BAcc"),("youden","Youden_J")]:
                    match(line[col], metrics[source]["point"], .000501)
                match(metrics["bacc"]["point"], (metrics["sens"]["point"]+metrics["spec"]["point"])/2)
                match(metrics["youden"]["point"], 2*metrics["bacc"]["point"]-1)
                for name in ("sens","spec","acc","bacc"):
                    match(v["gaps"]["d_"+name]["point"], group[groups[-1]][name]-group[groups[0]][name])
                for suffix, key in (("", "point"),("_p", "p_raw"),("_Holm", "p_holm")):
                    match(line["Delta_"+label+suffix], v["gaps"][gap][key], .000501)
                if op == "spec=0.80":
                    results = main["metrics"][model]["Overall"]
                    for k in ("sens","spec"):
                        match(metrics[k]["point"], results[k]["point"])
                    correct = (results["tp"]+results["tn"])/results["n"] if ds=="ddi" else results["acc"]["point"]
                    match(metrics["acc"]["point"], correct)
                    if model in ("M4a","M4b"):
                        print(ds, model, "AUC %.3f, gap %+.1f pp, Holm %.3f" %
                              (main["metrics"][model]["Overall"]["auc"]["point"], 100*v["gaps"][gap]["point"],
                               v["gaps"][gap]["p_holm"]))
                count += 1
            for key in ("d_sens","d_spec","d_acc","d_bacc"):
                adjusted = holm({m:v["gaps"][key]["p_raw"] for m,v in models.items()})
                for m,v in models.items():
                    match(adjusted[m], v["gaps"][key]["p_holm"])
                families += 1
    print(f"Checked {count} operating-point rows and {families} six-model Holm families.")


def changes():
    train = get(FAIR/"fair_training_results.json")["pad"]
    fusion = get(FAIR/"fair_fusion_results.json")["pad_fusion"]
    tests = [v for v in rows(FAIR,7) if v["Dataset"]=="PAD"]
    for data, pair, strategy, model in [
        (train, "M4b_A2_GroupDRO vs M4b_A0_ERM", "A2_GroupDRO", "M4b"),
        (fusion, "M2+M4a vs M4a", "FeatureFusion", "M4a"),
    ]:
        comp = data["comparisons"][pair]
        cand, base = (data["models"][key] for key in pair.split(" vs "))
        def rates(x):
            a, b, c = [x["groups"][k]["spec"] for k in ("<50","50-64",">=65")]
            return c-a, max(a,b,c)-min(a,b,c), min(a,b,c)
        g1,r1,w1 = rates(cand)
        g0,r0,w0 = rates(base)
        match(comp["dd_ext_gap"]["point"],g1-g0)
        match(comp["d_abs_gap"]["point"],r0-r1)
        match(comp["d_worst"]["point"],w1-w0)
        match(comp["d_auc"]["point"],cand["overall"]["auc"]["point"]-base["overall"]["auc"]["point"])
        row, = [v for v in tests if v["Strategy"]==strategy and v["Backbone"]==model]
        for margin in (0.01,0.02,0.03):
            if str(comp["d_auc"]["ci95"][0] > -margin) != row[f"NI_{margin:.2f}"]:
                raise ValueError("Noninferiority mismatch")
        print(f"{strategy}: signed change {100*(g1-g0):+.1f} pp, range reduction {100*(r0-r1):+.1f} pp, "
              f"minimum gain {100*(w1-w0):+.1f} pp.")


if __name__ == "__main__":
    manifest = ROOT / "SHA256SUMS.txt"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"File changed: {name}")
        print("Archive file checksums match.")
    benchmark()
    changes()
