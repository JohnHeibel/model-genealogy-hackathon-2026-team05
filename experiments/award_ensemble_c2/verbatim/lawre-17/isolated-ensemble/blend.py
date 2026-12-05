"""Fixed 3:1 probability ensemble of two no-twins forecasts."""
import json
import sys
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
root = here.parents[2]
v2 = root / "reid-1/runs/candidate-isolated-v2"
trace = here.parent / "isolated-odds"
sys.path.insert(0, str(root / "reid-1/repo/challenge"))
from probe_scoring import dry_run

def read(path):
    return json.loads(path.read_text())

def save(name, data):
    (here / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")

def run(mode):
    held = read(here.parent / "isolated-v2-odds/held.json")
    a = held
    b = read(trace / "public.json")
    if mode == "final":
        a = read(v2 / "predictions.json")
        a.update(held)
        b = read(trace / "predictions.json")
        assert set(a) == set(b) and len(a) == 43
    if mode == "pilot":
        a = {k:g for k,g in a.items() if k.split("/")[-1][:6] in {"d3b383","397bf0"}}
    control = {s:{c:{t:g[c][t] for t in b[s][c]} for c in b[s]} for s,g in a.items()}
    out = {s:{c:{t:(3*p + b[s][c][t])/4 for t,p in row.items()} for c,row in g.items()} for s,g in control.items()}
    if mode == "final":
        assert all(out[k] == v for k,v in read(here / "public-update.json").items())
        assert all(len(g)==4 and all(len(row)==8 and all(0<=v<=1 for v in row.values()) for row in g.values()) for g in out.values())
        save("predictions",out)
        return
    for label,body in (("control",control),("update",out)):
        save(mode+"-"+label,body)
        score=dry_run(body)
        save(mode+"-"+label+"-score",score)
        by=score["public_student_scores"]
        six=[v for k,v in by.items() if k.split("/")[-1][:6] not in {"fe289b","1332fa","f1321c"}]
        print(mode,label,round(score["public_score"],4),round(mean(six),4),flush=True)

if __name__ == "__main__":
    run(sys.argv[1])
