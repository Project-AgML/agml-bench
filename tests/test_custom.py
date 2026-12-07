import json

import pytest
import yaml

from agml_bench import bench, custom, pipeline
from agml_bench.eval.items import AcrossPool
from agml_bench.eval.runner import Benchmark
from agml_bench.sampling import rng_for

CFG = {"sampling": {"seed": 0, "samples_per_class": 2, "split_priority": ["test", "train"],
                    "itt": {"per_stratum": 5, "max_per_dataset": 250, "fill_to_cap": True, "primary_keys": [],
                            "max_stratum_values": 60}}}


@pytest.fixture(scope="module")
def full():
    return bench.load("agml-full-v1")


def _recs(n=40):
    return [{"ref": {"file": "data/x.parquet", "row": i, "split": "test" if i < 10 else "train"},
             "keys": ["a" if i % 2 else "b"], "ann": {}, "strata": {}} for i in range(n)]


def _select(recs, select, exclude=(), task="image_classification"):
    job = {"select": select, "exclude": [pipeline._ref_key(r["ref"]) for r in exclude], "seed": 0}
    recs, idx, _ = pipeline.select_custom(recs, "ds", task, job, CFG, rng_for(0, "ds"))
    return [recs[i] for i in idx]


def test_select_rules():
    recs = _recs()
    assert len(_select(recs, {"n_images": 7})) == 7
    assert all(r["ref"]["split"] == "test" for r in _select(recs, {"n_images": 7}))  # preferred split first
    assert {r["ref"]["split"] for r in _select(recs, {"splits": ["train"], "all": True})} == {"train"}
    assert len(_select(recs, {"splits": ["train"], "all": True})) == 30
    per_class = _select(recs, {"samples_per_class": 3})
    assert sorted(r["keys"][0] for r in per_class) == ["a"] * 3 + ["b"] * 3
    left = _select(recs, {"all": True}, exclude=recs[:5])
    assert len(left) == 35 and not {r["ref"]["row"] for r in left} & set(range(5))
    from agml_bench.build import sample_id

    ids = [sample_id("ds", recs[i]["ref"]) for i in (3, 17)]
    assert [r["ref"]["row"] for r in _select(recs, {"sample_ids": ids})] == [3, 17]
    with pytest.raises(Exception, match="no rows in splits"):
        _select(recs, {"splits": ["validation"]})
    with pytest.raises(Exception, match="not found"):
        _select(recs, {"sample_ids": ids}, exclude=recs[3:4])


def test_select_is_seeded():
    recs = _recs()
    a = _select(recs, {"n_images": 5})
    assert a == _select(recs, {"n_images": 5})
    job = {"select": {"n_images": 5}, "exclude": [], "seed": 1}
    r2, idx, _ = pipeline.select_custom(recs, "ds", "image_classification", job, CFG, rng_for(1, "ds"))
    assert a != [r2[i] for i in idx]


def _write(tmp_path, spec, name="spec.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(spec))
    return p


def test_spec_validation(tmp_path):
    with pytest.raises(custom.SpecError, match="built-in"):
        custom.load_spec(_write(tmp_path, {"name": "agml-full-v1", "items": []}))
    with pytest.raises(custom.SpecError, match="unknown spec keys"):
        custom.load_spec(_write(tmp_path, {"name": "x", "dataset": {}}))
    with pytest.raises(custom.SpecError, match="either items"):
        custom.load_spec(_write(tmp_path, {"name": "x", "items": [], "datasets": {"a": {}}}))
    with pytest.raises(custom.SpecError, match="unknown rules"):
        custom.load_spec(_write(tmp_path, {"name": "x", "datasets": {"a": {"n_image": 3}}}))


def test_plan_pins_base_revision_and_excludes(full, tmp_path):
    spec = {"name": "wheat-x", "exclude": ["agml-full-v1"],
            "datasets": {"wheat_head_counting": {"n_images": 50}, "bean_disease_uganda": {"revision": "latest", "exclude": []}}}
    jobs = {j["entry"]["name"]: j for j in custom.plan(spec, tmp_path, full)}
    w = jobs["wheat_head_counting"]
    assert w["revision"] == full.manifests["wheat_head_counting"]["hf_sha"]
    assert len(w["exclude"]) == len(full.manifests["wheat_head_counting"]["samples"]) == 10
    assert w["select"] == {"n_images": 50} and w["seed"] == 0
    assert jobs["bean_disease_uganda"]["revision"] is None and jobs["bean_disease_uganda"]["exclude"] == []
    with pytest.raises(custom.SpecError, match="at most one"):
        custom.plan({"name": "x", "datasets": {"wheat_head_counting": {"n_images": 5, "all": True}}}, tmp_path, full)
    matched = custom.plan({"name": "x", "match": {"only": "^bean_disease"}}, tmp_path, full)
    assert {j["entry"]["name"] for j in matched} == {"bean_disease_uganda", "bean_disease_classification_tanzania"}


def test_subset_bundle(full, tmp_path):
    ids = [r["item_id"] for r in full.raw_items if r["dataset"] == "bean_disease_uganda"][:7]
    (tmp_path / "ids.txt").write_text("# hard items\n" + "\n".join(ids) + "\n")
    spec = _write(tmp_path, {"name": "bean-sub-v1", "items": "ids.txt"})
    b = custom.create(spec, None, tmp_path / "benchmarks", echo=lambda *a: None)
    assert b.check() == [] and not b.builtin
    assert [r["item_id"] for r in b.raw_items] == ids
    assert list(b.manifests) == ["bean_disease_uganda"]
    assert {s["sample_id"] for s in b.manifests["bean_disease_uganda"]["samples"]} == {r["sample_id"] for r in b.raw_items}
    assert b.spec["base"] == {"name": "agml-full-v1", "hash": full.hash} and b.spec["kind"] == "subset"
    assert (b.path / "spec.yaml").exists() and "spec.yaml" in b.spec["files"]
    assert bench.load(str(b.path)).hash == b.hash
    with pytest.raises(FileExistsError):
        custom.create(spec, None, tmp_path / "benchmarks")
    (tmp_path / "ids.txt").write_text("nope:oeq\n")
    with pytest.raises(custom.SpecError, match="not in agml-full-v1"):
        custom.create(_write(tmp_path, {"name": "bean-sub-v2", "items": "ids.txt"}), None, tmp_path / "benchmarks")


def test_search_path(full, tmp_path, monkeypatch):
    ids = [r["item_id"] for r in full.raw_items][:3]
    spec = _write(tmp_path, {"name": "tiny-v1", "items": ids})
    custom.create(spec, None, tmp_path / "elsewhere", echo=lambda *a: None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(KeyError):
        bench.load("tiny-v1")
    monkeypatch.setenv("AGML_BENCH_PATH", str(tmp_path / "elsewhere"))
    assert bench.load("tiny-v1").name == "tiny-v1" and "tiny-v1" in bench.list_bundles()
    assert bench.load("agml-full-v1").builtin


def _fake_run_many(base):
    """Stand-in for the download: index records from the base manifest plus extra rows, then select_custom, and write
    meta.json and samples.jsonl as run_dataset does (no images, no network)."""
    from agml_bench.build import sample_id

    def run_many(cfg, config_path, entries, data_dir, timeout, from_manifest, train=False, bundle=None, custom_dir=None):
        for e in entries:
            job = json.loads((custom_dir / f"{e['name']}.json").read_text())
            labels = sorted({s["ann"]["label"] for s in base.manifests[e["name"]]["samples"]})
            recs = [{"ref": {"file": "data/f.parquet", "row": i, "split": "train", "config": "default"},
                     "keys": [labels[i % len(labels)]], "ann": {"label": labels[i % len(labels)]}, "strata": {}}
                    for i in range(60)]
            recs, idx, _ = pipeline.select_custom(recs, e["name"], e["task"], job, cfg, rng_for(job["seed"], e["name"]))
            d = pipeline.dataset_dir(data_dir, e)
            d.mkdir(parents=True)
            samples = []
            for i in idx:
                sid = sample_id(e["name"], recs[i]["ref"])
                samples.append({"sample_id": sid, "dataset": e["name"], "ref": recs[i]["ref"], "keys": recs[i]["keys"],
                                "label": recs[i]["ann"]["label"], "images": [f"images/{sid}.jpg"], "strata": {}})
            (d / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
            (d / "meta.json").write_text(json.dumps({
                "name": e["name"], "task": e["task"], "hf_repo": e["hf_repo"], "hf_sha": job["revision"] or "f" * 40,
                "sampling_hash": "x", "created": "now", "info": {}, "strata_keys": None, "catalog": e,
                "benchmark": {"name": job["benchmark"], "custom": True}, "custom": job["select"], "n_samples": len(samples)}))
        return {"ok": [e["name"] for e in entries], "failed": [], "seconds": 0, "log": None}

    return run_many


def test_sampled_bundle(full, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "run_many", _fake_run_many(full))
    spec = _write(tmp_path, {"name": "bean-12-v1", "description": "12 bean images", "seed": 3,
                             "formats": ["mcqa_across", "oeq"],
                             "datasets": {"bean_disease_uganda": {"n_images": 12, "splits": ["train"]}}})
    data = tmp_path / "data"
    b = custom.create(spec, data, tmp_path / "benchmarks", echo=lambda *a: None)
    assert b.check() == [] and b.spec["kind"] == "sampled" and b.spec["images"] == 12
    assert b.spec["items"]["total"] == 24 and {r["format"] for r in b.raw_items} == {"mcqa_across", "oeq"}
    assert all(p.startswith("base-data/classification/bean_disease_uganda/") for r in b.raw_items for p in r["images"])
    m = b.manifests["bean_disease_uganda"]
    assert m["hf_sha"] == full.manifests["bean_disease_uganda"]["hf_sha"] and m["custom"] == {"n_images": 12, "splits": ["train"]}
    assert m["catalog"] == full.entry("bean_disease_uganda")
    # distractors come from the base benchmark's classes, not only what is in the data dir
    across = [r for r in b.raw_items if r["format"] == "mcqa_across"]
    own = {c.lower() for r in across for c in r["class_names"]}
    assert any(c.lower() not in own for r in across for c in r["choices"][:3])
    # the local copy matches the bundle, and runs use the frozen items
    assert bench.data_status(b, data) == {"bean_disease_uganda": "done"}
    run = Benchmark(data, bench=str(b.path))
    assert len(run.items) == 24 and run.args["benchmark"]["path"] == str(b.path)
    # a rerun (e.g. after a failed dataset) reuses what is already sampled; another benchmark's samples are refused
    import shutil

    shutil.rmtree(b.path)
    monkeypatch.setattr(pipeline, "run_many", lambda *a, **k: pytest.fail("downloaded again"))
    assert custom.create(spec, data, tmp_path / "benchmarks", echo=lambda *a: None).hash == b.hash
    with pytest.raises(custom.SpecError, match="separate --data-dir"):
        custom.create(_write(tmp_path, {"name": "bean-other-v1", "datasets": {"bean_disease_uganda": {"n_images": 5}}}),
                      data, tmp_path / "benchmarks")


def test_across_pool_from_bundle(full, tmp_path):
    pool = AcrossPool(tmp_path, bundle=full)
    n = sum(len(v) for v in pool.by_bucket.values())
    assert n > 500 and len(AcrossPool(tmp_path).by_bucket) == 0
