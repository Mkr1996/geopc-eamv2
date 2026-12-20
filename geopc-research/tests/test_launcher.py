"""Verify launcher branch logic without access to a scheduler or any NERSC account."""

import os
import subprocess

from utils import HERE, save


def test_submission_and_status(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()

    # Minimal shell stubs only in this private temporary directory.
    def executable(name, command):
        p = b / name
        p.write_text("#!/usr/bin/env bash\n" + command + "\n")
        p.chmod(0o700)

    executable("squeue", 'cat "$PSCRATCH/queue"')
    executable("sacct", "echo COMPLETED")
    executable("showquota", "echo pscratch")
    executable(
        "iris",
        'echo "Project Charged(user) Allocated(user) Charged Allocated"; echo "m5289 5 80 15 90"',
    )
    executable(
        "sbatch",
        'echo "$@" >>"$PSCRATCH/calls"; if [[ "$1" == --parsable ]]; then echo 890101; fi',
    )
    (tmp_path / "queue").touch()
    base = tmp_path / "geopc-e3sm/1y-QT-12-3351bf21"
    phases = {
        "1y": dict(masks="samples/m.json"),
        "30d": dict(masks="smoke_30d/samples/m.json"),
    }
    save(
        base / "pilot_status.json",
        dict(
            status="COMPLETE", job="63282295", config=dict(moisture="QT"), phases=phases
        ),
    )
    for tag, folder in [("1y", base), ("30d", base / "smoke_30d")]:
        save(
            folder / "preprocessed/provenance.json", dict(status="COMPLETE", blocks=[])
        )
        save(base / phases[tag]["masks"], dict(status="COMPLETE", blocks=[]))
        for p in (
            "regional_blocks/layout.npz",
            "inventory/records.csv",
            "config/preprocessing.json",
        ):
            (folder / p).parent.mkdir(exist_ok=True, parents=True)
            (folder / p).touch()
    import sys

    env = dict(
        PATH=str(b) + ":" + os.environ["PATH"],
        USER="test",
        GEOPC_PYTHON=sys.executable,
        PYTHONPATH=os.pathsep.join(sys.path),
        HOME=str(tmp_path),
        PSCRATCH=str(tmp_path),
        NERSC_HOST="perlmutter",
    )

    def run(name):
        return subprocess.run(
            ["bash", str(HERE / "run.sh"), name],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
        )

    assert run("world").returncode != 0
    result = run("pilot")
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert (
        len(calls) == 2
        and calls[0].startswith("--test-only")
        and calls[1].startswith("--parsable")
    )
    assert "-N 1 -C cpu -A m5289 -q regular -t 180" in calls[1]
    (tmp_path / "queue").write_text("890101\n")
    assert run("pilot").returncode != 0
    assert run("status").returncode == 0
    assert len((tmp_path / "calls").read_text().splitlines()) == 2
