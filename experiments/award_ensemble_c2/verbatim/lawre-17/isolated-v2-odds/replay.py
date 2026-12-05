"""Replay isolated-v2 public folds and the frozen isolated-odds update."""
import json
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
agents = Path.home() / "agents"
reid = agents / "reid-1"
source = reid / "runs/candidate-isolated-v2"
sys.path[:0] = [str(source), str(reid / "repo/challenge"), str(here.parent / "isolated-odds")]
from build_isolated import CHECK, MODEL, TRACE, finalize
from combine import combine, read, isolated
from experiments2 import cell_stats, group_of, predict_variant, selfid_isolated, zfeat
from probe_scoring import dry_run
from tune_mapping import to_grid
import numpy as np

def save(name, data):
    (here / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")

def heldout():
    john = agents / "john-2/runs"
    raw70 = agents / "lawrence-2/runs"
    st = {s:e for s,e in read(reid / "repo/challenge/students.json")["students"].items() if e["split"] == "public"}
    def features(text, dirs, spec):
        rows = [json.loads(x) for x in text.read_text().splitlines() if x.strip()]
        return zfeat(cell_stats(st, {}, rows, dirs, 1024, *spec))
    answers = features(john / "reffree/texts_sys.jsonl", [reid / "runs/score-public/scores", raw70 / "w70-score-answers/scores"], MODEL.feats)
    traces = features(john / "reason-all/code/texts_reason.jsonl", [john / "reason-all/scores", raw70 / "w70-score-reason/scores"], TRACE)
    ids = {}
    for d in (john / "selfid-all", raw70 / "w70-selfid"):
        for s,v in selfid_isolated(st,d).items():
            if v.any() and s not in ids:
                ids[s] = (v-v.mean())/v.std()
    assert set(st) == set(answers) == set(traces) == set(ids)
    train = [s for s,e in st.items() if e.get("base") != s and s != CHECK]
    assert len(train) == 6
    rows = {}
    for s,e in st.items():
        excluded = group_of(s, list(st))
        predict = predict_variant(MODEL, st, answers, ids, traces, [q for q in train if q not in excluded], excluded)
        rows[e["repo"]] = to_grid(finalize(predict(s)))
    return rows

def main(mode):
    obs = read(isolated)
    if mode == "pilot":
        save("held",heldout())
    rows = read(here / "held.json")
    if mode == "final":
        complete = read(source / "predictions.json")
        complete.update(rows)
        assert set(complete) == set(obs) and len(complete) == 43
        out = {s:combine(v, obs[s]) for s,v in complete.items()}
        assert all(out[s] == v for s,v in read(here / "public-update.json").items())
        save("predictions",out)
        return
    if mode == "pilot":
        rows = {s:v for s,v in rows.items() if s.split("/")[-1][:6] in {"378bfb","d0f25b"}}
    for name, body in (("control",{s:{c:{t:v for t,v in a.items() if t != "llama405"} for c,a in g.items()} for s,g in rows.items()}),("update",{s:combine(v, obs[s]) for s,v in rows.items()})):
        save(mode+"-"+name,body)
        score = dry_run(body)
        save(mode+"-"+name+"-score",score)
        print(mode,name,score["public_score"],statistics.mean(score["public_student_scores"].values()),flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
