"""Extract only the R79 measurements. Optional. Uses NumPy and the private archives."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

PINS = {
    "3353511": ("item", "Mike", 2, 2, [.43], "8acca240e5dded3120cf293112b7a9e7ab3b633ca3307b44094e60513257cbab"),
    "3353536": ("tag", "Nick", 0, 1, [.50, .58], "944c71080dca7e2fe9fa2eed1b6a6d3c922617c43c53972b7ab5f26c9e23332a"),
}
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract(folder, run):
    task, name, selected_layout, k, selected_angles, pin = PINS[run]
    receipt = folder / "receipt.json"
    assert digest(receipt) == pin
    record = read(receipt)
    assert str(record["run"]) == run and all(record["source_checks"].values())
    archive = "gate-" + task + "-self-num-0.npz"
    before = "before-" + task + "-self-num-0.json"
    files = [archive, before, "ok.json", "parameters.json", "model.json", "inputs.jsonl.gz"]
    for file in files:
        assert digest(folder / file) == record["files"][file], file
    model = read(folder / "model.json")
    assert (model["id"], model["sha"]) == (MODEL, REVISION)
    meta = read(folder / "ok.json")["meta"]
    assert meta["precision"] == "float32" and meta["layers"] == 36
    with gzip.open(folder / "inputs.jsonl.gz", "rt", encoding="utf-8") as f:
        x = json.load(f)
    with np.load(folder / archive, allow_pickle=False) as data:
        z = {field: data[field] for field in data.files}
    assert z["keys"].tolist() == [x["key"]] == read(folder / before)["keys"]
    assert z["joint"].tolist() == [[1,1],[1,2],[2,1],[2,2]]
    assert np.all(z["plan"] == [k,k,2,1024])
    assert z["angles"].tolist() == read(folder / before)["angles"]
    assert z["single_scores"].shape == (1,4,len(z["angles"]),2,5,6)
    assert z["single_scores"].dtype == np.float32
    words = x["values"]
    ids = [meta["token_ids"][" " + s] for s in words]
    assert (z["words"] == ids).all() and name == x["people"][0]
    result = dict(person=name, task=task, run=run, seed=x["seed"], key=x["key"],
                  receipt_sha256=pin, archive_sha256=record["files"][archive],
                  words=words, ids=ids, donor=k, layouts=[], cases=[])
    for b in range(4):
        t = (0,b)
        expected = z["expected"][t].tolist()
        assert expected == [meta["token_ids"][name], meta["token_ids"][":"]]
        assert expected == z["history"][t].tolist()
        prompt = x["raw"]["self"][b] + x["query"]["self"][b]
        assert name + ": " + words[0] + "." in prompt
        result["layouts"].append(dict(prompt=prompt, expected=expected))
        for j, theta in enumerate(z["angles"].tolist()):
            h = (0,b,j)
            case = dict(layout=b, angle=theta, focus=b==selected_layout and theta in selected_angles, arms={})
            for i, label in enumerate("PMT"):
                def obs(prefix, index, row):
                    ix = index + (row,)
                    scores = z[prefix+"scores"][ix]
                    top = int(z[prefix+"top"][ix])
                    assert top in ids and top == z[prefix+"token"][ix][0]
                    assert scores[ids.index(top)] == z[prefix+"peak"][ix][0] == scores.max()
                    return dict(logits=scores.tolist(), top=top, logZ=float(z[prefix+"logZ"][ix]))
                index = h+(i,) if i < 2 else t
                singles, joint, full = ("single_", "", "plain_") if i < 2 else ("base_", "real_", "clean_")
                arm = {axis: obs(singles,index,r) for r,axis in enumerate(["00","10","20","01","02"])}
                arm.update({axis: obs(joint,index,r) for r,axis in enumerate(["11","12","21","22"])})
                arm["full"] = obs(full,index,k-1)
                arm["history"] = z[full+"history"][index][k-1].tolist()
                assert arm["history"] == expected
                if i < 2:
                    for kind in ("K","V"):
                        vec = z[kind][index]
                        assert (vec[:,2-k] == 0).all()
                        arm[kind] = vec[:,k-1].tolist()
                    arm["nearest"] = int(z["near"][index][k-1])
                    arm["input_sha256"] = hashlib.sha256(z["source"][index].tobytes()).hexdigest()
                case["arms"][label] = arm
            result["cases"].append(case)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle = dict(schema=1, model=MODEL, revision=REVISION, dtype="FP32", layers=36,
                  groups=[extract(args.results / key,key) for key in reversed(PINS)])
    data = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",",":")) + "\n"
    args.output.write_bytes(data.encode("utf-8"))
    print("R79", len(data), digest(args.output))


if __name__ == "__main__":
    main()
