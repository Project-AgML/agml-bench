"""Custom benchmarks from a spec file (agml-bench bench create).

A custom benchmark is a normal frozen bundle (items, manifests, config, hash) written to ./benchmarks/<name>/ (or
--out), so `eval run --benchmark`, `data pull`, `data verify` and `eval check` work on it as on agml-full-v1. Two kinds:

Sampled: choose datasets and how to sample each; the samples are downloaded into --data-dir and items built from them.

    name: wheat-200-v1
    description: 200 wheat_head_counting images outside agml-full-v1
    base: agml-full-v1            # prompts, sampling config, judge; pinned revisions of its datasets
    seed: 0
    exclude: [agml-full-v1]       # never pick samples of these benchmarks (default: none)
    defaults: {samples_per_class: 5}   # rules for every dataset below unless it sets its own
    match: {task: [classification], only: "^bean"}   # optional: also every base dataset matching this
    formats: [mcqa_within, oeq]   # optional: only these item formats
    datasets:
      wheat_head_counting: {n_images: 200, splits: [train]}
      bean_disease_uganda: {sample_ids: ids.txt}      # a file (relative to the spec) or a list
      some_new_dataset: {revision: latest}            # not in the base: needs a synced catalog

  Rules per dataset: splits, split_priority, one of sample_ids | all | n_images | samples_per_class, itt (image-text
  sampling overrides), seed, revision (pinned: the base benchmark's, the default | latest | a commit sha), exclude.

Subset: a list of the base benchmark's item ids; nothing is downloaded and the base's images are reused.

    name: wheat-hard-v1
    base: agml-full-v1
    items: hard_ids.txt
"""

import json
import re
import shutil
from pathlib import Path

import yaml

from agml_bench import bench, pipeline
from agml_bench.bench import CATALOG_KEYS, DEFAULT, USER_DIR

RULE_KEYS = {"splits", "split_priority", "sample_ids", "all", "n_images", "samples_per_class", "itt", "seed", "revision",
             "exclude"}
SPEC_KEYS = {"name", "description", "base", "seed", "exclude", "defaults", "match", "formats", "datasets", "items"}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class SpecError(ValueError):
    pass


def _ids(value, spec_dir: Path) -> list[str]:
    """A list as given, or the lines of a file (relative to the spec; '#' comments and blank lines ignored)."""
    if isinstance(value, list):
        return [str(v) for v in value]
    p = Path(value)
    p = p if p.is_absolute() else spec_dir / p
    if not p.exists():
        raise SpecError(f"id file not found: {p}")
    return [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]


def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(spec, dict):
        raise SpecError("the spec must be a YAML mapping")
    if unknown := set(spec) - SPEC_KEYS:
        raise SpecError(f"unknown spec keys: {', '.join(sorted(unknown))} (allowed: {', '.join(sorted(SPEC_KEYS))})")
    name = spec.get("name")
    if not name or not NAME_RE.match(str(name)):
        raise SpecError("name: required; letters, digits, '.', '_' and '-' only")
    if (bench.BUNDLE_DIR / name).exists():
        raise SpecError(f"name {name!r} is a built-in benchmark; choose another")
    if ("items" in spec) == bool(spec.get("datasets") or spec.get("match")):
        raise SpecError("give either items (a subset of the base benchmark) or datasets/match (sampled), not both")
    for ds, rules in (spec.get("datasets") or {}).items():
        if unknown := set(rules or {}) - RULE_KEYS:
            raise SpecError(f"{ds}: unknown rules {', '.join(sorted(unknown))} (allowed: {', '.join(sorted(RULE_KEYS))})")
    if unknown := set(spec.get("defaults") or {}) - RULE_KEYS:
        raise SpecError(f"defaults: unknown rules {', '.join(sorted(unknown))}")
    return spec


def plan(spec: dict, spec_dir: Path, base: bench.Bundle) -> list[dict]:
    """One download job per dataset: catalog entry, revision, seed, exclusions and selection rules."""
    from agml_bench.catalog import load_catalog

    names = list(spec.get("datasets") or {})
    if m := spec.get("match"):
        names += [n for n in base.datasets(m.get("task"), m.get("only")) if n not in names]
    if not names:
        raise SpecError("no datasets selected")
    catalog = None
    excluded: dict[str, bench.Bundle] = {}
    jobs = []
    for n in names:
        rules = {**(spec.get("defaults") or {}), **((spec.get("datasets") or {}).get(n) or {})}
        if n in base.manifests:
            entry, pinned = base.entry(n), base.manifests[n]["hf_sha"]
        else:
            catalog = catalog or load_catalog()
            if not catalog or n not in catalog["datasets"]:
                raise SpecError(f"{n}: not in {base.name}" + ("" if catalog else " and no catalog (agml-bench catalog sync)")
                                + ("; unknown dataset" if catalog else ""))
            e = catalog["datasets"][n]
            entry, pinned = {k: e.get(k) for k in CATALOG_KEYS}, e.get("hf_sha")
        rev = rules.get("revision", "pinned")
        revision = pinned if rev == "pinned" else None if rev == "latest" else str(rev)
        ex = []
        for bname in rules.get("exclude", spec.get("exclude") or []):
            if bname not in excluded:
                excluded[bname] = bench.load(bname)
            mm = excluded[bname].manifests.get(n)
            ex += [pipeline._ref_key(s["ref"]) for s in mm["samples"]] if mm else []
        select = {k: v for k, v in rules.items() if k not in ("revision", "exclude", "seed")}
        if "sample_ids" in select:
            select["sample_ids"] = _ids(select["sample_ids"], spec_dir)
        if sum(k in select for k in ("sample_ids", "all", "n_images", "samples_per_class")) > 1:
            raise SpecError(f"{n}: give at most one of sample_ids, all, n_images, samples_per_class")
        jobs.append({"benchmark": spec["name"], "entry": entry, "revision": revision,
                     "seed": int(rules.get("seed", spec.get("seed", 0))), "exclude": ex, "select": select})
    return jobs


def _rel(path: str, data_dir: Path) -> str:
    return str(Path(path).resolve().relative_to(data_dir.resolve()))


def create(spec_path: Path, data_dir: Path | None, out_root: Path | None = None, timeout: int | None = None,
           overwrite: bool = False, echo=print) -> bench.Bundle:
    from agml_bench.config import load_config
    from agml_bench.eval.items import FORMATS, AcrossPool, build_items

    spec_path = Path(spec_path)
    spec = load_spec(spec_path)
    out = Path(out_root or USER_DIR) / spec["name"]
    if out.exists():
        raise FileExistsError(f"{out} exists: a frozen benchmark is never overwritten; use a new name")
    base = bench.load(spec.get("base", DEFAULT))
    extra = {"spec.yaml": spec_path.read_bytes()}
    kind = {"base": {"name": base.name, "hash": base.hash}}
    desc = spec.get("description") or f"custom benchmark from {spec_path.name}"

    if "items" in spec:
        ids = set(_ids(spec["items"], spec_path.parent))
        items = [r for r in base.raw_items if r["item_id"] in ids]
        if missing := ids - {r["item_id"] for r in items}:
            raise SpecError(f"{len(missing)} item ids are not in {base.name}, e.g. {sorted(missing)[:3]}")
        sids = {r["sample_id"] for r in items}
        manifests = {n: {**m, "samples": [s for s in m["samples"] if s["sample_id"] in sids]}
                     for n, m in base.manifests.items() if any(s["sample_id"] in sids for s in m["samples"])}
        return bench.write_bundle(out, spec["name"], desc, items, manifests, base.config_path.read_bytes(),
                                  base.spec["judge"]["model"], extra, {**kind, "kind": "subset"})

    if data_dir is None:
        raise SpecError("a sampled benchmark needs --data-dir (where its images are downloaded)")
    data_dir = Path(data_dir).resolve()
    jobs = plan(spec, spec_path.parent, base)
    cfg = load_config(base.config_path)

    todo, conflicts = [], []
    for j in jobs:
        meta = pipeline.read_meta(data_dir, j["entry"])
        if meta is None:
            todo.append(j)
        elif (meta.get("benchmark") or {}).get("name") == spec["name"] and meta.get("custom") == j["select"] \
                and (j["revision"] is None or meta.get("hf_sha") == j["revision"]):
            continue  # finished in an earlier attempt
        elif overwrite:
            todo.append(j)
        else:
            owner = (meta.get("benchmark") or {}).get("name") or "agml-bench sample"
            conflicts.append(f"{j['entry']['name']} (from {owner})")
    if conflicts:
        raise SpecError(f"{data_dir} already holds other samples of {', '.join(conflicts)}; use a separate --data-dir "
                        f"for each custom benchmark (or --overwrite to replace them)")

    names = [j["entry"]["name"] for j in jobs]
    echo(f"{spec['name']}: {len(jobs)} datasets, {len(jobs) - len(todo)} already sampled, {len(todo)} to download")
    if todo:
        job_dir = data_dir / ".custom" / spec["name"]
        job_dir.mkdir(parents=True, exist_ok=True)
        for j in todo:
            (job_dir / f"{j['entry']['name']}.json").write_text(json.dumps(j))
        res = pipeline.run_many(cfg, str(base.config_path), [j["entry"] for j in todo], data_dir,
                                timeout or cfg["download"]["timeout_s"], False, custom_dir=job_dir)
        shutil.rmtree(job_dir, ignore_errors=True)
        try:
            job_dir.parent.rmdir()
        except OSError:
            pass
        if res["failed"]:
            reasons = [f"{n}: {json.loads(pipeline.failure_path(data_dir, n).read_text())['reason']}" for n in res["failed"]]
            raise RuntimeError(f"{len(res['failed'])} datasets failed, nothing frozen (rerun to retry):\n  " + "\n  ".join(reasons))

    tasks = sorted({pipeline.TASK_DIRS[j["entry"]["task"]] for j in jobs})
    formats = spec.get("formats")
    if formats and (bad := set(formats) - {f for fs in FORMATS.values() for f in fs}):
        raise SpecError(f"unknown formats: {', '.join(sorted(bad))}")
    only = "^(?:" + "|".join(re.escape(n) for n in names) + ")$"
    built, skipped = build_items(data_dir, tasks, formats, only, pool=AcrossPool(data_dir, bundle=base))
    for s in skipped:
        echo(f"  no items: {s['dataset']} ({s['reason']})")
    items = []
    for it in built:
        r = it.to_dict()
        r["images"] = [_rel(p, data_dir) for p in r["images"]]
        items.append(r)
    used = {r["dataset"] for r in items}
    if not used:
        raise SpecError("no items were built")
    manifests = {}
    for j in jobs:
        n = j["entry"]["name"]
        if n in used:
            meta, samples = pipeline.read_meta(data_dir, j["entry"]), pipeline.read_samples(data_dir, j["entry"])
            manifests[n] = {**pipeline.manifest_dict(meta, samples), "catalog": j["entry"], "custom": j["select"]}
    return bench.write_bundle(out, spec["name"], desc, items, manifests, base.config_path.read_bytes(),
                              base.spec["judge"]["model"], extra, {**kind, "kind": "sampled"})
