import gzip
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.splat.scan_challenger import MAGIC, development_gate, read_model, sample_blocks
from namma.core.jsonio import load_strict, write_json


def test_development_trajectory_blocks_and_buffers():
    ids = [str(i) for i in range(480)]
    fit, dev = sample_blocks(ids)
    assert set(fit).isdisjoint(dev)
    assert set(int(k)//24 for k in fit).isdisjoint(int(k)//24 for k in dev)
    assert all(3 <= int(k)%24 < 21 for k in fit)
    with pytest.raises(ValueError, match="Insufficient trajectory"):
        sample_blocks(ids[:24])


def test_development_gate_requires_coverage_and_local_non_regression():
    assert development_gate([20]*3, [20.3]*3, [.8]*3).startswith("retain privately")
    assert "coverage" in development_gate([20]*3, [22]*3, [.1, .8, .8])
    assert "reject" in development_gate([20]*3, [22, 22, 19.5], [.8]*3)
    assert "reject" in development_gate([20]*3, [20]*3, [.8]*3)
    with pytest.raises(ValueError):
        development_gate([], [], [])
    with pytest.raises(ValueError):
        development_gate([20], [np.nan], [1])


def test_spz_decoding_signed_positions_and_corruption(tmp_path):
    path = tmp_path/"one.spz"
    header = struct.pack("<IIIBBBB", MAGIC, 2, 1, 0, 12, 1, 0)
    body = bytes.fromhex("00f0ff001000000000") + bytes(10)
    path.write_bytes(gzip.compress(header + body))
    _, _, fields, positions = read_model(path)
    assert positions.tolist() == [[-1., 1., 0.]]
    assert fields["sh"].shape == (1, 0)
    path.write_bytes(gzip.compress(header + body[:-1]))
    with pytest.raises(ValueError, match="payload size"):
        read_model(path)


def test_private_launch_preserves_run_and_rejects_duplicate(tmp_path, monkeypatch):
    from namma.studio import jobs, splat
    from namma.studio.projects import ProjectStore
    store = ProjectStore(tmp_path/"projects")
    doc = store.create("comparison")
    pid = doc["project_id"]
    rid = "run-20261125-170553-4407"
    project = store.path(pid)
    root = project/"runs"/rid
    write_json(root/"60_texture/splat.json", {"poses": "Polycam LiDAR scan, arkit poses"})
    source = root/"90_package/scene/splat.spz"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"shipped")
    write_json(root/"65_splat/status.json", {"status": "done", "result": {"splats": 3}})
    write_json(project/"project.json", {**doc, "runs": [{"run_id": rid}]})
    monkeypatch.setattr(jobs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(splat, "available", lambda: (True, None))
    monkeypatch.setattr(splat, "find_keyframes_zip", lambda project: project/"archive.zip")
    launches = []
    def spawn(args, log):
        launches.append(args)
        assert not log.is_relative_to(project)
        return SimpleNamespace(pid=os.getpid())
    monkeypatch.setattr(jobs, "_spawn", spawn)
    manager = jobs.JobManager(store)
    manager.start_splat(pid, rid, compare_appearance=True)
    assert "--compare-appearance" in launches[0]
    with pytest.raises(jobs.JobError):
        manager.start_splat(pid, rid, compare_appearance=True)
    manager.cancel_splat(pid, rid)
    assert (jobs.comparison_work(project, rid)/"CANCEL").exists()
    assert not (root/"65_splat/CANCEL").exists()
    assert load_strict(root/"65_splat/status.json")["result"] == {"splats": 3}
    assert source.read_bytes() == b"shipped"
