"""Smoke and consistency checks. Uses an ephemeral, CPU-only Workbench database."""
import os
import runpy
import tempfile
from pathlib import Path

if not __debug__:
    raise RuntimeError("Tests require assertions. Remove -O.")
HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "verify.py"))
audit["verify"]()


def check():
    from intr_wrkbnch.server import app
    from intr_wrkbnch.tools import r79 as tool
    from starlette.testclient import TestClient
    assert Path(tool.__file__).resolve() == HERE / "r79.py"
    assert len(tool.CASES) == 24
    for name, (group, case) in tool.CASES.items():
        for i, fmt in enumerate(("FP32","FP16","BF16","两位小数","三位小数")):
            actual = tool.compare(group, case, fmt)
            expected = audit["compare"](group, case, audit["FORMATS"][i])
            assert actual["groups"].replace("=", "").replace(" ", "") == expected["partition"]
            assert actual["diff"] == expected["mismatches"] and actual["bound"] == expected["bound"]
            for j, mode in enumerate(tool.MODES):
                arm = "PM"[j % 2]
                inp = tool.R79Inputs(案例=name, 读取=mode, 导出=fmt, 对照=arm, 层号=35,
                                     详情=("答案对比","单项分数","原题与来源","交互分解","全部设置")[j])
                out = tool.r79(inp, None)
                data = out["data"]
                assert data["r79"]["V"] == case["arms"][arm]["V"]
                assert data["r79"]["K"] == case["arms"][arm]["K"]
                assert data["bound"] == expected["bound"] and len(out["plots"]) == 2
                b = str(group["donor"])
                key = (b+b,"00",b+"0","0"+b,"full")[j]
                for a,row in zip("PMT",out["table"]["rows"],strict=True):
                    item = case["arms"][a][key]
                    assert row[:2] == [a,group["words"][group["ids"].index(item["top"])]]
                    assert abs(float(row[3])-audit["margin"](group,item)) < 1e-7
    with TestClient(app) as tc:
        status = tc.get("/api/status").json()
        assert not status["tool_load_errors"], status["tool_load_errors"]
        tools = tc.get("/api/tools").json()
        assert len(tools) == 78 and sum(t["name"]=="r79" for t in tools) == 1
        lesson, = [x for x in tc.get("/api/help").json()["lessons"] if x["id"]=="r79"]
        assert len(lesson["steps"]) == 7
        run = tc.post("/api/run/r79", json={}).json()
        assert run["status"] == "done" and run["data"]["archive"] == "3353536"
        for step in lesson["steps"]:
            assert tc.post("/api/run/r79", json=step["inputs"]).json()["status"] == "done"
        replay = tc.post("/api/runs/1/replay").json()
        assert replay["status"] == "done" and replay["data"] == run["data"]
        assert tc.get("/api/status").json()["stack"] == status["stack"]
    print("OK: 120 partitions, 600 readout combinations, 78 tools, 7 steps, History replay.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="r79-test-") as tmp:
        os.environ.update(WB_DATA=tmp, HF_HOME=tmp, HF_HUB_OFFLINE="1",
                          CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        check()
