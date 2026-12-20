import hashlib, io, json, sys, zipfile
sys.path.insert(0, "geopc-research")
from review import review

with zipfile.ZipFile("results/study.zip") as z:
    jobs = json.loads(z.read("index.json"))
    assert len({r["stage"] for r in jobs["included"]}) == 13
    for r in jobs["included"]:
        stage = r["stage"]
        b = z.read(stage + "/" + r["file"])
        assert jobs["states"][stage] == "COMPLETED"
        assert hashlib.sha256(b).hexdigest() == r["sha256"]
        if stage.startswith(("world", "pilot")):
            review(io.BytesIO(b))
    print("PASS - all 13 reports verified")
