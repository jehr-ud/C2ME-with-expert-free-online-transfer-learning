#!/usr/bin/env python3
"""Baseline EF-OnTL experiment automation (orchestration only).

- Does NOT modify EF-OnTL algorithm/hyperparameters.
- Runs existing entrypoints (run_cartpole.py / run_pacman.py) sequentially.
- Uses EFONTL_SEED / EFONTL_METRICS_DIR env vars (read by entrypoints).
- Consolidates per-run CSVs into *_all.csv (idempotent, no duplicate rows).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
RESULTS_BASE = Path(os.environ.get("EFONTL_RESULTS_BASE") or (EXPERIMENTS / "results" / "efontl")).resolve()
CONFIGS = {
    "cartpole": EXPERIMENTS / "configs" / "cart-pole_params.json",
    "pacman": EXPERIMENTS / "configs" / "pacman_params.json",
}
ENTRYPOINTS = {
    "cartpole": EXPERIMENTS / "run_cartpole.py",
    "pacman": EXPERIMENTS / "run_pacman.py",
}
DEFAULT_SEEDS = [7, 21, 42, 84, 123]
CSV_NAMES = ["episodes.csv", "source_selection.csv", "transfer_events.csv", "run_summary.csv"]


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def validate_configs(envs):
    errors = []
    for env in envs:
        cfg = CONFIGS[env]
        if not cfg.exists():
            errors.append(f"missing config: {cfg}")
            continue
        data = _read_json(cfg)
        # Basic structural checks against restored EF-OnTL reference shape
        for section in ("training", "dqn_agent", "transfer", "experiment"):
            if section not in data:
                errors.append(f"{cfg}: missing section '{section}'")
        tr = data.get("training", {})
        for k in ("num_episodes", "num_agents", "max_episode_steps"):
            if k not in tr:
                errors.append(f"{cfg}: missing training.{k}")
        exp = data.get("experiment", {})
        if "num_simulations" not in exp:
            errors.append(f"{cfg}: missing experiment.num_simulations")
        # Ensure no C2ME/protocol keys injected
        if "protocol" in data or "c2me" in json.dumps(data).lower():
            errors.append(f"{cfg}: contains unexpected protocol/c2me key (EF-OnTL baseline must be clean)")
    return errors


def parse_seeds(arg: str | None) -> list[int]:
    if not arg:
        return list(DEFAULT_SEEDS)
    out = []
    for part in arg.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise ValueError("no seeds provided")
    return out


def _load_index_rows():
    idx = RESULTS_BASE / "_index.csv"
    if not idx.exists():
        return []
    with idx.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_key(row):
    # Identity of a planned execution: (environment, seed, method).
    # config_name is derived from the canonical original config per environment;
    # omitting it here keeps status/skip/retry robust in integration tests too.
    return (row.get("environment", ""), str(row.get("seed", "")), row.get("method", ""))


def find_latest_status(env: str, cfg_name: str, seed: int, method: str = "EF-OnTL"):
    rows = _load_index_rows()
    matches = [r for r in rows if _index_key(r) == (env_name(env), str(seed), method)]
    if not matches:
        return None
    # last write wins (file is append/upsert by run_id; but retries create new run_id) so take last
    return matches[-1]


def env_name(env: str) -> str:
    return "CartPole-v1" if env == "cartpole" else "ALE/MsPacman-v5"


def planned_runs(envs, seeds):
    runs = []
    for env in envs:
        cfg = CONFIGS[env]
        for seed in seeds:
            runs.append({
                "env": env,
                "seed": seed,
                "config": cfg,
                "config_name": cfg.name,
                "entrypoint": ENTRYPOINTS[env],
            })
    return runs


def run_one(spec, python_exe: str, dry_run: bool = False, force: bool = False):
    env = spec["env"]
    seed = spec["seed"]
    cfg = spec["config"]
    existing = find_latest_status(env, cfg.name, seed)
    if existing and existing.get("status") == "completed" and not force:
        return {"skipped": True, "reason": "already_completed", "run_id": existing.get("run_id"), **spec}

    if dry_run:
        return {"skipped": True, "reason": "dry_run", **spec}

    RESULTS_BASE.mkdir(parents=True, exist_ok=True)
    before = set(p.name for p in RESULTS_BASE.iterdir() if p.is_dir())
    cmd = [python_exe, str(spec["entrypoint"])]
    env_vars = os.environ.copy()
    env_vars["EFONTL_SEED"] = str(seed)
    env_vars["EFONTL_METRICS_DIR"] = str(RESULTS_BASE)
    # Explicitly pin to the ORIGINAL config (no hyperparam changes). Relative to experiments/ cwd.
    # EFONTL_CONFIG_OVERRIDE is ONLY for isolated integration tests with reduced configs.
    env_vars["EFONTL_CONFIG_FILE"] = os.environ.get("EFONTL_CONFIG_OVERRIDE") or f"configs/{cfg.name}"
    # Ensure imports resolve as when running from experiments/
    print(f"[RUN] env={env} seed={seed} config={cfg.name}")
    print(f"      cmd={' '.join(cmd)}")
    print(f"      EFONTL_SEED={seed} EFONTL_METRICS_DIR={RESULTS_BASE}")
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(EXPERIMENTS), env=env_vars)
    elapsed = round(time.time() - started, 2)
    after_dirs = [p for p in RESULTS_BASE.iterdir() if p.is_dir()]
    new_dirs = sorted([p for p in after_dirs if p.name not in before], key=lambda p: p.stat().st_mtime)
    # also detect by seed+config+env in case of name collision logic; prefer newest matching
    env_prefix = "CartPole-v1" if env == "cartpole" else "ALE_MsPacman-v5"
    matches = [p for p in after_dirs if p.name.startswith(env_prefix) and f"_seed{seed}_" in p.name and cfg.stem in p.name]
    run_dir = (sorted(matches, key=lambda p: p.stat().st_mtime)[-1] if matches else (new_dirs[-1] if new_dirs else None))

    status = "completed" if proc.returncode == 0 else "failed"
    # Trust manifest if present
    manifest_status = None
    run_id = run_dir.name if run_dir else None
    manifest = None
    if run_dir and (run_dir / "manifest.json").exists():
        try:
            manifest = _read_json(run_dir / "manifest.json")
            manifest_status = manifest.get("status")
            run_id = manifest.get("run_id", run_id)
        except Exception:
            pass
    effective = manifest_status or status

    # Preserve legacy log tied to this specific run_id BEFORE any possible retry
    # (entrypoints reopen the legacy log with "w", so a retry would overwrite it).
    if run_dir:
        legacy_log = (
            EXPERIMENTS / f"seed{seed}_cart-pole.log"
            if env == "cartpole"
            else EXPERIMENTS / f"exploration_pacman_seed{seed}.log"
        )
        if legacy_log.exists():
            logs_dir = Path(run_dir) / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            dest = logs_dir / legacy_log.name
            if not dest.exists():
                import shutil as _shutil
                _shutil.copy2(legacy_log, dest)

    # Robustness: if the process failed before observer wrote a manifest/run dir,
    # record a minimal failure entry in _index.csv so status is traceable/retryable.
    if effective != "completed" and manifest is None:
        RESULTS_BASE.mkdir(parents=True, exist_ok=True)
        idx = RESULTS_BASE / "_index.csv"
        row = {
            "run_id": run_id or f"FAILED-{env}-seed{seed}-{int(time.time())}",
            "environment": env_name(env),
            "method": "EF-OnTL",
            "seed": seed,
            "config_name": cfg.name,
            "config_path": str(cfg),
            "start_time": "",
            "end_time": _utc_now(),
            "status": "failed" if proc.returncode != 0 else effective,
            "error_message": f"process exited with code {proc.returncode}; no manifest produced (early failure/interruption)",
            "git_commit": "",
        }
        file_exists = idx.exists()
        with idx.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                w.writeheader()
            w.writerow(row)
        run_id = row["run_id"]

    return {
        "skipped": False,
        "env": env,
        "seed": seed,
        "config": str(cfg),
        "returncode": proc.returncode,
        "status": effective,
        "run_id": run_id,
        "run_dir": str(run_dir) if run_dir else None,
        "elapsed_seconds": elapsed,
    }


def cmd_validate(args):
    envs = resolve_envs(args.target)
    errs = validate_configs(envs)
    if errs:
        for e in errs:
            print(f"[INVALID] {e}")
        return 1
    for env in envs:
        cfg = CONFIGS[env]
        data = _read_json(cfg)
        print(f"[OK] {cfg}")
        print(f"     sha256={_sha256_file(cfg)}")
        print(f"     num_episodes={data['training']['num_episodes']} num_agents={data['training']['num_agents']} num_simulations={data['experiment']['num_simulations']}")
    return 0


def resolve_envs(target: str):
    if target == "all":
        return ["cartpole", "pacman"]
    if target in ("cartpole", "pacman"):
        return [target]
    raise ValueError(f"unknown target: {target}")


def cmd_run(args):
    envs = resolve_envs(args.target)
    seeds = parse_seeds(args.seeds)
    errs = validate_configs(envs)
    if errs:
        for e in errs:
            print(f"[INVALID] {e}")
        return 2
    specs = planned_runs(envs, seeds)
    print(f"[PLAN] envs={envs} seeds={seeds} total_runs={len(specs)} sequential=1")
    results = []
    for spec in specs:
        res = run_one(spec, python_exe=args.python, dry_run=args.dry_run, force=args.force)
        results.append(res)
        if res.get("skipped"):
            print(f"[SKIP] env={spec['env']} seed={spec['seed']} reason={res.get('reason')} run_id={res.get('run_id')}")
        else:
            print(f"[DONE] env={spec['env']} seed={spec['seed']} status={res.get('status')} rc={res.get('returncode')} run_id={res.get('run_id')} elapsed={res.get('elapsed_seconds')}s")
            if res.get("returncode", 0) != 0 and not args.keep_going:
                print("[ABORT] stopping on failure (use --keep-going to continue)")
                break
    # summary
    ok = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") == "failed")
    skipped = sum(1 for r in results if r.get("skipped"))
    print(f"[SUMMARY] completed={ok} failed={failed} skipped={skipped} total={len(results)}")
    return 1 if failed else 0


def cmd_status(args):
    envs = resolve_envs(args.target)
    seeds = parse_seeds(args.seeds)
    rows = _load_index_rows()
    print(f"[STATUS] results_base={RESULTS_BASE}")
    print(f"{'env':8} {'seed':>5} {'status':12} {'run_id'}")
    for env in envs:
        cfg = CONFIGS[env]
        for seed in seeds:
            matches = [r for r in rows if _index_key(r) == (env_name(env), str(seed), "EF-OnTL")]
            if not matches:
                print(f"{env:8} {seed:>5} {'missing':12} -")
            else:
                # show all (retries create multiple run_ids)
                for m in matches:
                    print(f"{env:8} {seed:>5} {m.get('status','?'):12} {m.get('run_id','')}")
    return 0


def cmd_retry_failed(args):
    envs = resolve_envs(args.target)
    seeds = parse_seeds(args.seeds)
    # only retry seeds whose LATEST status is failed/missing/interrupted/running; skip completed
    to_retry = []
    for spec in planned_runs(envs, seeds):
        latest = find_latest_status(spec['env'], spec['config_name'], spec['seed'])
        status = (latest or {}).get('status')
        if status == 'completed':
            print(f"[SKIP] env={spec['env']} seed={spec['seed']} reason=already_completed run_id={latest.get('run_id')}")
            continue
        reason = status or 'missing'
        print(f"[RETRY] env={spec['env']} seed={spec['seed']} previous_status={reason}")
        to_retry.append(spec)
    if not to_retry:
        print("[SUMMARY] nothing to retry")
        return 0
    # run selected (force allows rerun; but we already filtered completed)
    class A: pass
    a = A()
    a.target = args.target; a.seeds = args.seeds; a.python = args.python; a.dry_run = False; a.force = True; a.keep_going = args.keep_going
    # manual loop
    results=[]
    for spec in to_retry:
        res = run_one(spec, python_exe=args.python, dry_run=False, force=True)
        results.append(res)
        print(f"[DONE] env={spec['env']} seed={spec['seed']} status={res.get('status')} rc={res.get('returncode')} run_id={res.get('run_id')} elapsed={res.get('elapsed_seconds')}s")
        if res.get('returncode',0)!=0 and not args.keep_going:
            print("[ABORT] stopping on failure (use --keep-going to continue)")
            break
    ok = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") == "failed")
    print(f"[SUMMARY] completed={ok} failed={failed} retried={len(results)}")
    return 1 if failed else 0


def _csv_rows(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f)), f  # not usable; reopen


def read_csv_rows(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader), (reader.fieldnames or [])


def consolidate(results_base: Path = RESULTS_BASE):
    """Idempotent consolidation: rebuild *_all.csv from per-run CSVs, dedup by row hash."""
    results_base.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted([p for p in results_base.iterdir() if p.is_dir()])
    report = {}
    for name in CSV_NAMES:
        out_name = name.replace('.csv', '_all.csv')
        out_path = results_base / out_name
        all_rows = []
        fieldnames = []
        seen = set()
        for rd in run_dirs:
            p = rd / name
            if not p.exists():
                continue
            rows, fns = read_csv_rows(p)
            for fn in fns:
                if fn not in fieldnames:
                    fieldnames.append(fn)
            for r in rows:
                # stable dedup key: run_id + full row content
                key_src = json.dumps(r, sort_keys=True, ensure_ascii=False)
                key = hashlib.sha256(key_src.encode('utf-8')).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                all_rows.append(r)
        # write atomically
        tmp = out_path.with_suffix('.csv.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        tmp.replace(out_path)
        report[out_name] = {"rows": len(all_rows), "runs_scanned": len(run_dirs)}
    # also rebuild a clean index view from manifests? no, keep _index.csv as-is (observer-owned).
    return report


def cmd_consolidate(args):
    report = consolidate(RESULTS_BASE)
    print(f"[CONSOLIDATE] base={RESULTS_BASE}")
    for k, v in report.items():
        print(f"  - {k}: rows={v['rows']} runs_scanned={v['runs_scanned']}")
    return 0


def cmd_report(args):
    # compact report for human
    rows = _load_index_rows()
    by = {}
    for r in rows:
        k = (r.get('environment'), r.get('seed'), r.get('config_name'))
        by.setdefault(k, []).append(r)
    print(f"[REPORT] index_rows={len(rows)} unique_env_seed_configs={len(by)}")
    for (env, seed, cfg), items in sorted(by.items(), key=lambda x:(str(x[0][0]), int(x[0][1] or 0))):
        statuses = [i.get('status') for i in items]
        print(f"  {env} seed={seed} cfg={cfg} runs={len(items)} statuses={statuses}")
    return 0


def main():
    p = argparse.ArgumentParser(description="EF-OnTL baseline automation (sequential, no algorithm changes)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp, include_seeds=True):
        sp.add_argument('target', choices=['cartpole','pacman','all'])
        if include_seeds:
            sp.add_argument('--seeds', default=','.join(map(str, DEFAULT_SEEDS)), help='Comma-separated seeds (default: 7,21,42,84,123)')
        sp.add_argument('--python', default=sys.executable, help='Python executable to run entrypoints')

    sp = sub.add_parser('validate', help='Validate original configs exist and match EF-OnTL shape')
    add_common(sp, include_seeds=False)
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser('run', help='Run experiments sequentially (skips completed unless --force)')
    add_common(sp)
    sp.add_argument('--dry-run', action='store_true')
    sp.add_argument('--force', action='store_true', help='Run even if already completed (creates new run_id; does not overwrite)')
    sp.add_argument('--keep-going', action='store_true', help='Continue remaining runs after a failure')
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser('status', help='Show per-seed status from _index.csv')
    add_common(sp)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser('retry-failed', help='Retry only failed/missing/interrupted runs (never reruns completed)')
    add_common(sp)
    sp.add_argument('--keep-going', action='store_true')
    sp.set_defaults(func=cmd_retry_failed)

    sp = sub.add_parser('consolidate', help='Rebuild consolidated *_all.csv from per-run CSVs (idempotent)')
    sp.set_defaults(func=cmd_consolidate)

    sp = sub.add_parser('report', help='Compact report from _index.csv')
    sp.set_defaults(func=cmd_report)

    args = p.parse_args()
    return args.func(args)

if __name__ == '__main__':
    raise SystemExit(main())
