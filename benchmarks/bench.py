"""Benchmark orchestrator. Every job runs in a fresh process (benchmarks/worker.py) in the
environment its backends need, so memory peaks never accumulate across configurations.

    B=".venvs/bench/bin/python benchmarks/bench.py"
    $B verify        # slow contract tests, one backend per pytest process
    $B coverage      # probe MT pairs / TTS languages from each adapter
    $B pilot         # 3 items per stage on the pilot directions -> results/bench/pilot/
    $B estimate      # runtime estimate of the full plan from the pilot
    $B all           # Phases 1-3, resumable (benchmarks/run.sh wraps it in caffeinate)
    $B run asr|mt|tts|pivot / judge / comet / select / e2e / concurrent   # one step

Runs under .venvs/bench (scoring needs sacrebleu/jiwer); the orchestrator itself never
loads a model: each job is a fresh worker process in the environment it needs.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import (  # noqa: E402
    CODES,
    DIRECTIONS,
    ENVS,
    N_SPEECH,
    N_TEXT,
    N_TTS,
    RESULTS,
    ROOT,
    hf_env,
    read_jsonl,
)

WORKER = ROOT / "benchmarks" / "worker.py"


def catalog():
    """Import lazily: catalog reads data/darija_ref.txt; keep bench.py importable anywhere."""
    from benchmarks import catalog as c

    return c


def launch(
    job: dict, env_name: str = "bench", timeout: int = 4 * 3600, results: Path = RESULTS
) -> int:
    py = ENVS[env_name] / "bin" / "python"
    env = hf_env()
    env["S2ST_BENCH_RESULTS"] = str(results)
    label = json.dumps({k: v for k, v in job.items() if k not in ("rows", "params")})
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {env_name}: {label}", flush=True)
    log = results / "logs" / f"{int(t)}-{job['stage']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        try:
            code = subprocess.run(
                [str(py), str(WORKER), json.dumps(job)], env=env, cwd=ROOT,
                stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
            ).returncode  # fmt: skip
        except subprocess.TimeoutExpired:
            code = -9
    note = {0: "ok", 1: "error (see runs file)", 75: "ABORTED by memory guard", -9: "timeout"}
    print(f"    -> {note.get(code, code)} in {time.time() - t:.0f} s  (log {log})")
    return code


# --- verify ------------------------------------------------------------------------------------

VERIFY = {
    "bench": [
        "faster-whisper",
        "mlx-whisper",
        "mlx-parakeet",
        "mlx-moulsot",
        "mlx-fihria",
        "nllb",
        "terjman",
        "hy-mt3",
        "translategemma",
        "atlas-chat",
        "pivot-nllb",
        "kokoro",
        "kittentts",
        "pocket-tts",
        "mms-tts",
        "mlx-qwen3-tts",
        "phonon",
        "chattts",
        "omnivoice",
        "irodori-tts",
    ],
    "bench-habibi": ["habibi"],
}
"""One pytest process per backend keyword, so two models are never resident together."""


def cmd_verify(_: argparse.Namespace) -> None:
    out = RESULTS / "verify"
    out.mkdir(parents=True, exist_ok=True)
    for env_name, keywords in VERIFY.items():
        pytest = ENVS[env_name] / "bin" / "pytest"
        for kw in keywords:
            log = out / f"contract-{env_name}-{kw}.log"
            last = log.read_text().strip().splitlines()[-1:] if log.exists() else []
            if last and " passed" in last[0] and "failed" not in last[0] and "error" not in last[0]:
                continue
            with log.open("w") as f:
                subprocess.run([str(pytest), "tests/test_contracts.py", "-m", "slow", "-k", kw,
                                "-rA", "--tb=line", "-p", "no:cacheprovider"], env=hf_env(),
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)  # fmt: skip
            print(f"{env_name:13} {kw:15} {log.read_text().strip().splitlines()[-1]}", flush=True)


HABIBI_ENV_CHECK = {
    "faster-whisper-small": "faster-whisper", "mlx-whisper-turbo": "mlx-whisper",
    "mlx-parakeet-v3": "mlx-parakeet", "mlx-moulsot": "mlx-moulsot",
    "mlx-fihria-0.6b": "mlx-fihria and not 1.7b", "mlx-fihria-1.7b": "mlx-fihria-1.7b",
    "nllb-600m": "nllb and not pivot", "terjman-large": "terjman", "hy-mt3-1.8b": "hy-mt3",
    "translategemma-4b": "translategemma", "atlas-chat-2b": "atlas-chat",
}  # fmt: skip
"""ASR and MT contract tests re-run in bench-habibi (torch 2.8, mlx-audio 0.6.5): a Habibi
configuration may only use components that pass there."""


def cmd_verify_habibi(_: argparse.Namespace) -> None:
    from benchmarks.common import append_jsonl

    out = RESULTS / "verify" / "habibi-env.jsonl"
    done = {r["key"] for r in read_jsonl(out)}
    pytest = ENVS["bench-habibi"] / "bin" / "pytest"
    for backend_id, expr in HABIBI_ENV_CHECK.items():
        if backend_id in done:
            continue
        p = subprocess.run([str(pytest), "tests/test_contracts.py", "-m", "slow", "-k", expr, "-q",
                            "-p", "no:cacheprovider"], env=hf_env(), cwd=ROOT,
                           capture_output=True, text=True)  # fmt: skip
        last = (p.stdout.strip().splitlines() or [""])[-1]
        passed = p.returncode == 0 and " passed" in last
        append_jsonl(out, {"key": backend_id, "passed": passed, "summary": last})
        print(f"bench-habibi {backend_id:22} {last}", flush=True)


# --- coverage ----------------------------------------------------------------------------------


def cmd_coverage(_: argparse.Namespace) -> None:
    c = catalog()
    done = {r["key"] for r in read_jsonl(RESULTS / "coverage-runs.jsonl") if r["status"] == "ok"}
    for spec in (*c.MT, *c.TTS):
        job = {"stage": "coverage", "backend": spec.id, "lang": "all"}
        if f"coverage|{spec.id}|all" not in done:
            launch(job, spec.env)


def coverage() -> dict[str, dict]:
    """backend id -> {"langs": set (TTS) or "pairs": set (MT) or "langs" declared (ASR)}."""
    c = catalog()
    cov: dict[str, dict] = {b.id: {"stage": "asr", "langs": set(b.asr_langs)} for b in c.ASR}
    for r in read_jsonl(RESULTS / "coverage.jsonl"):
        entry = cov.setdefault(r["backend"], {"stage": c.ALL[r["backend"]].stage, "langs": set(),
                                              "pairs": set()})  # fmt: skip
        if r["supported"]:
            if "src" in r:
                entry["pairs"].add((r["src"], r["tgt"]))
            else:
                entry["langs"].add(r["lang"])
    if "qwen3-tts-mlx" in cov:  # same adapter and weights; only the MLX cache cap differs
        cov["qwen3-tts-mlx-uncapped"] = {
            "stage": "tts",
            "langs": set(cov["qwen3-tts-mlx"]["langs"]),
            "pairs": set(),
        }
    if "omnivoice-clone-ary" in cov:  # the cloned-voice variant is for Darija only
        cov["omnivoice-clone-ary"]["langs"] &= {"ary"}
    return cov


# --- plan --------------------------------------------------------------------------------------


def plan(stage: str, directions=None, limit=None) -> list[tuple[dict, str]]:
    """(job, env) pairs for Phase 1. `directions` restricts to these (src, tgt) pairs."""
    c, cov = catalog(), coverage()
    srcs = {s for s, _ in directions} if directions else set(CODES)
    tgts = {t for _, t in directions} if directions else set(CODES)
    jobs: list[tuple[dict, str]] = []
    if stage == "asr":
        for b in c.ASR:
            for lang in sorted(cov[b.id]["langs"] & srcs):
                jobs.append(
                    ({"stage": "asr", "backend": b.id, "lang": lang, "limit": limit}, b.env)
                )
    elif stage == "mt":
        pairs = set(directions) if directions else set(DIRECTIONS)
        for b in c.MT:
            for s, t in sorted(cov.get(b.id, {}).get("pairs", set()) & pairs):
                jobs.append(
                    (
                        {"stage": "mt", "backend": b.id, "src": s, "tgt": t, "n": limit or N_TEXT},
                        b.env,
                    )
                )
    elif stage == "tts":
        for b in c.TTS:
            for lang in sorted(cov.get(b.id, {}).get("langs", set()) & tgts):
                jobs.append(
                    ({"stage": "tts", "backend": b.id, "lang": lang, "n": limit or N_TTS}, b.env)
                )
    return jobs


def job_key(job: dict) -> str:
    """Same as worker.job_key (kept here: bench.py must not import s2st or torch)."""
    stage = job["stage"]
    if stage == "mt":
        return f"mt|{job['backend']}|{job['src']}-{job['tgt']}"
    if stage in ("e2e", "concurrent"):
        return f"{stage}|{job['asr']}+{job['mt']}+{job['tts']}|{job['src']}-{job['tgt']}"
    if stage == "judge":
        return f"judge|{job['asr']}|{job['source']}|{job['lang']}"
    return f"{stage}|{job['backend']}|{job['lang']}"


def complete(job: dict, expected: int, results: Path = RESULTS) -> bool:
    """True when every item of this job is already in the results file."""
    key = job_key(job)
    n = len({r["item"] for r in read_jsonl(results / f"{job['stage']}.jsonl") if r["key"] == key})
    return n >= expected


def expected_items(job: dict) -> int:
    if job["stage"] == "asr":
        return job.get("limit") or N_SPEECH
    return job.get("n") or (N_TEXT if job["stage"] == "mt" else N_TTS)


def cmd_run(args: argparse.Namespace) -> None:
    jobs = pivot_jobs() if args.stage == "pivot" else plan(args.stage)
    if args.only:
        jobs = [(j, e) for j, e in jobs if args.only in json.dumps(j)]
    todo = [(j, e) for j, e in jobs if not complete(j, expected_items(j))]
    print(f"{args.stage}: {len(jobs)} configurations, {len(todo)} to run")
    for job, env_name in todo:
        launch(job, env_name)


# --- pilot and estimate ------------------------------------------------------------------------

PILOT_DIRECTIONS = [("en", "fr")]
"""After the reboot: one direction (the first pilot also ran ary->ja, kept in pilot-prereboot)."""
PILOT = RESULTS / "pilot"
PILOT_DIRS = [RESULTS / "pilot-prereboot", PILOT]
"""Estimate sources, later ones override earlier ones per (stage, backend)."""


def pilot_jobs() -> list[tuple[dict, str]]:
    """3 items per stage on the pilot direction(s), every backend that supports them."""
    jobs = [x for stage in ("asr", "mt", "tts") for x in plan(stage, PILOT_DIRECTIONS, limit=3)]
    # Backends never piloted yet (fihrIA-1.7B was added after the first pilot): 3 items on
    # their first language, so the estimate covers them.
    seen = {
        (r["stage"], r["backend"])
        for d in PILOT_DIRS
        for st in ("asr", "mt", "tts")
        for r in read_jsonl(d / f"{st}.jsonl")
    } | {(j["stage"], j["backend"]) for j, _ in jobs}
    for stage in ("asr", "mt", "tts"):
        for job, env_name in plan(stage, limit=3):
            if (stage, job["backend"]) not in seen:
                jobs.append((job, env_name))
                seen.add((stage, job["backend"]))
    return jobs


PILOT_E2E = [
    {"stage": "e2e", "src": "en", "tgt": "fr", "asr": "mlx-whisper-turbo", "mt": "hy-mt3-1.8b",
     "tts": "kokoro", "limit": 3},
]  # fmt: skip


def judge_jobs(results: Path, judges: dict[str, str]) -> list[tuple[dict, str]]:
    """One judge job per (TTS backend, language): transcribe its kept wavs."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in read_jsonl(results / "tts.jsonl"):
        groups[(r["backend"], r["lang"])].append(
            {"item": r["item"], "wav": r["wav"], "ref": r["ref"]}
        )
    jobs = []
    for (backend, lang), rows in sorted(groups.items()):
        if lang in judges:
            jobs.append(({"stage": "judge", "asr": judges[lang], "source": f"tts:{backend}",
                          "lang": lang, "rows": rows}, "bench"))  # fmt: skip
    return jobs


def cmd_pilot(_: argparse.Namespace) -> None:
    for job, env_name in pilot_jobs():
        if not complete(job, expected_items(job), PILOT):
            launch(job, env_name, results=PILOT)
    judges = {lang: "mlx-whisper-turbo" for lang in CODES} | {"ary": "mlx-moulsot"}
    for job, env_name in judge_jobs(PILOT, judges):
        if not complete(job, len(job["rows"]), PILOT):
            launch(job, env_name, results=PILOT)
    for job in PILOT_E2E:
        path = PILOT / "configs" / f"{job['src']}-{job['tgt']}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config_yaml(job["asr"], job["mt"], job["tts"], job["src"], job["tgt"]))
        job = {**job, "config": str(path)}
        if not complete(job, 3, PILOT):
            launch(job, "bench", results=PILOT)


def pilot_costs() -> tuple[dict, dict]:
    """From the pilot files: per (stage, backend) mean item seconds and per-run overhead
    seconds (process start + imports + cold load + warm-up = run wall time - timed items).
    Later pilot directories override earlier ones."""
    mean, overhead = {}, {}
    for d in PILOT_DIRS:
        item: dict[tuple[str, str], list[float]] = defaultdict(list)
        keyed: dict[str, float] = defaultdict(float)
        over: dict[tuple[str, str], list[float]] = defaultdict(list)
        for stage in ("asr", "mt", "tts", "judge", "e2e"):
            for r in read_jsonl(d / f"{stage}.jsonl"):
                secs = r.get("total_s") or sum(r["times"].values())
                item[(stage, _who(r))].append(secs)
                keyed[r["key"]] += secs
            for r in read_jsonl(d / f"{stage}-runs.jsonl"):
                if r["status"] == "ok":
                    over[(stage, _who(r["job"]))].append(
                        r["finished"] - r["started"] - keyed[r["key"]]
                    )
        mean |= {k: statistics.mean(v) for k, v in item.items()}
        overhead |= {k: statistics.mean(v) + 2.0 for k, v in over.items()}  # + interpreter start
    return mean, overhead


def _who(r: dict) -> str:
    """The cost key of a result row or job: its backend, the judge ASR, or 'e2e'."""
    return "e2e" if r["stage"] == "e2e" else (r.get("backend") or r["asr"])


def cmd_estimate(_: argparse.Namespace) -> None:
    item, over = pilot_costs()
    any_over = statistics.mean(over.values())
    lines: list[tuple[str, int, float]] = []

    def add(label: str, jobs: list[tuple[dict, str]], stage: str, n_items: int) -> None:
        secs, missing = 0.0, set()
        for job, _ in jobs:
            k = (stage, job["backend"])
            if k not in item:
                missing.add(job["backend"])
                continue
            secs += over.get(k, any_over) + (n_items + 1) * item[k]
        lines.append((label + (f" (no pilot: {', '.join(sorted(missing))})" if missing else ""),
                      len(jobs), secs))  # fmt: skip

    asr_jobs, mt_jobs, tts_jobs = plan("asr"), plan("mt"), plan("tts")
    for b in sorted({j["backend"] for j, _ in asr_jobs}):
        add(f"ASR  {b}", [x for x in asr_jobs if x[0]["backend"] == b], "asr", N_SPEECH)
    for b in sorted({j["backend"] for j, _ in mt_jobs}):
        add(f"MT   {b}", [x for x in mt_jobs if x[0]["backend"] == b], "mt", N_TEXT)
    for b in sorted({j["backend"] for j, _ in tts_jobs}):
        add(f"TTS  {b}", [x for x in tts_jobs if x[0]["backend"] == b], "tts", N_TTS)

    # Pivots for the 14 Darija pairs not involving English: two hops per sentence.
    hop = statistics.mean([item.get(("mt", "nllb-600m"), 0), item.get(("mt", "hy-mt3-1.8b"), 0)])
    lines.append(
        ("MT   pivots (14 Darija pairs, 2 hops)", 14, 14 * (2 * any_over + 2 * hop * (N_TEXT + 1)))
    )
    judge = [v for (st, _), v in item.items() if st == "judge"]
    j_item = statistics.mean(judge) if judge else 1.0
    j_over = statistics.mean([v for (st, _), v in over.items() if st == "judge"] or [any_over])
    lines.append(
        (
            "TTS  round-trip judge ASR",
            len(tts_jobs),
            len(tts_jobs) * (j_over + (N_TTS + 1) * j_item),
        )
    )
    n_mt = len(mt_jobs) + 14
    lines.append(
        (
            "MT   COMET wmt22-comet-da (own process, ~15 seg/s assumed)",
            n_mt,
            120 + n_mt * N_TEXT / 15,
        )
    )
    e2e = [v for (st, _), v in item.items() if st == "e2e"]
    e_item = statistics.mean(e2e) if e2e else 5.0
    e_over = statistics.mean([v for (st, _), v in over.items() if st == "e2e"] or [any_over])
    lines.append(("E2E  72 directions x 20 items", 72, 72 * (e_over + (N_SPEECH + 1) * e_item)))
    lines.append(("E2E  judge ASR on output speech", 72, 72 * (j_over + (N_SPEECH + 1) * j_item)))
    lines.append(("E2E  'all three loaded' memory snapshot (load only)", 72, 72 * e_over))
    lines.append(
        (
            "CONC 4 directions x 20 files, concurrent (+ shared sequential)",
            4,
            4 * (e_over + 20 * e_item),
        )
    )
    print(f"{'part':72} {'configs':>7} {'minutes':>8}")
    for label, n, secs in lines:
        print(f"{label:72} {n:7d} {secs / 60:8.1f}")
    total = sum(x[2] for x in lines)
    print(f"{'TOTAL':72} {'':7} {total / 60:8.1f}   (= {total / 3600:.1f} h)")
    (RESULTS / "estimate.json").write_text(json.dumps({"total_s": total, "parts": lines}) + "\n")
    print("\npilot means: item seconds per (stage, backend); overhead = load + warm-up + start")
    for k in sorted(item):
        print(
            f"  {k[0]:5} {k[1]:30} item {item[k]:6.2f} s   overhead {over.get(k, float('nan')):6.1f} s"
        )


# --- Phase 1 extras: judges, pivots, COMET --------------------------------------------------

DARIJA_PIVOT_PAIRS = [(s, t) for s, t in DIRECTIONS if "ary" in (s, t) and "en" not in (s, t)]
"""The 14 Darija pairs that do not involve English (ary<->fr included, next to Atlas-Chat)."""


def judges() -> dict[str, str]:
    """One fixed judge ASR per language: the best ASR of the ASR phase (tie -> faster)."""
    from benchmarks import analyze

    table = analyze.asr_summary()
    out = {}
    for lang in CODES:
        best = analyze.best_asr(lang, table)
        if best:
            out[lang] = best["backend"]
    return out


def pivot_jobs() -> list[tuple[dict, str]]:
    """Pivots through English with the best measured direct hop on each side."""
    from benchmarks import analyze

    table = analyze.mt_summary()
    jobs = []
    for s, t in DARIJA_PIVOT_PAIRS:
        first, second = analyze.best_mt(s, "en", table, True), analyze.best_mt("en", t, table, True)
        if first and second:
            bid = f"pivot:{first['backend']}>{second['backend']}"
            jobs.append(({"stage": "mt", "backend": bid, "src": s, "tgt": t, "n": N_TEXT}, "bench"))
    return jobs


def run_jobs(jobs: list[tuple[dict, str]], expected=expected_items) -> None:
    todo = [(j, e) for j, e in jobs if not complete(j, expected(j))]
    print(f"{len(jobs)} configurations, {len(todo)} to run", flush=True)
    for job, env_name in todo:
        launch(job, env_name)


def cmd_judge(_: argparse.Namespace) -> None:
    j = judges()
    (RESULTS / "judges.json").write_text(json.dumps(j, indent=2) + "\n")
    print("judges:", j)
    run_jobs(judge_jobs(RESULTS, j), expected=lambda job: len(job["rows"]))


def cmd_comet(_: argparse.Namespace) -> None:
    py = ENVS["bench-comet"] / "bin" / "python"
    env = hf_env()
    env["S2ST_BENCH_RESULTS"] = str(RESULTS)
    log = RESULTS / "logs" / f"{int(time.time())}-comet.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        code = subprocess.run([str(py), str(ROOT / "benchmarks" / "comet_score.py")], env=env,
                              cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode  # fmt: skip
    print(f"COMET -> exit {code} (log {log})")


# --- Phase 2: selection, configs, end to end -------------------------------------------------

MEMORY_LIMIT_GB = 16.0
"""Combined peak footprint of the three components, from Phase 1 with the MLX cap on."""
RECOMMENDED = ROOT / "configs" / "recommended"


def _env_ok(asr: str, mt: str, tts: str) -> str | None:
    """The environment in which all three components run, or None."""
    c = catalog()
    envs = {c.ALL[tts].env}
    if "bench-habibi" in envs:
        ok = {r["key"] for r in read_jsonl(RESULTS / "verify" / "habibi-env.jsonl") if r["passed"]}
        hops = mt.removeprefix("pivot:").split(">")
        if asr not in ok or any(h not in ok for h in hops):
            return None
        return "bench-habibi"
    return "bench"


def candidates(src: str, tgt: str, excluded: set[tuple[str, str, str]] = frozenset()) -> list[dict]:
    """Every measured (ASR, MT, TTS) combination for one direction, with its estimates."""
    from benchmarks import analyze

    asr = [r for r in analyze.asr_summary() if r["lang"] == src and r["status"] == "ok"]
    mt = [
        r
        for r in analyze.mt_summary()
        if (r["src"], r["tgt"]) == (src, tgt) and r["status"] == "ok"
    ]
    tts = [r for r in analyze.tts_summary() if r["lang"] == tgt and r["status"] == "ok"
           and r["err"] is not None and r["backend"] != "qwen3-tts-mlx-uncapped"]  # fmt: skip
    out = []
    for a in asr:
        audio = a["audio_s"] / a["n"]
        for m in mt:
            for t in tts:
                ids = (a["backend"], m["backend"], t["backend"])
                env = _env_ok(*ids)
                if env is None or ids in excluded:
                    continue
                mem = a["mem"]["footprint"] + m["mem"]["footprint"] + t["mem"]["footprint"]
                item = a["mean"] + m["mean"] + t["mean"]
                out.append({"asr": a["backend"], "mt": m["backend"], "tts": t["backend"],
                            "env": env, "asr_err": a["err"], "asr_metric": a["metric"],
                            "chrf": m["chrf"], "comet": m["comet"], "tts_err": t["err"],
                            "tts_metric": t["metric"], "mem_gb": mem, "est_item_s": item,
                            "est_rtf": item / audio})  # fmt: skip
    return out


def select(src: str, tgt: str, excluded=frozenset()) -> tuple[dict | None, dict]:
    """The Phase 2 rule, applied mechanically:
    1. feasible = combined peak footprint <= 16 GB and estimated end-to-end RTF < 1;
    2. best MT chrF; keep every combination within 1 chrF of it;
    3. among those, best ASR error (WER/CER); keep within 1 point;
    4. among those, best TTS round-trip error; keep within 1 point;
    5. among those, the fastest (lowest estimated time per item)."""
    from benchmarks.analyze import TIE_QUALITY as tie

    cands = candidates(src, tgt, excluded)
    feasible = [c for c in cands if c["mem_gb"] <= MEMORY_LIMIT_GB and c["est_rtf"] < 1]
    info = {"candidates": len(cands), "feasible": len(feasible)}
    if not feasible:
        return None, info
    pool = feasible
    best = max(c["chrf"] for c in pool)
    pool = [c for c in pool if c["chrf"] >= best - tie]
    best = min(c["asr_err"] for c in pool)
    pool = [c for c in pool if c["asr_err"] <= best + tie]
    best = min(c["tts_err"] for c in pool)
    pool = [c for c in pool if c["tts_err"] <= best + tie]
    info["final_pool"] = len(pool)
    return min(pool, key=lambda c: c["est_item_s"]), info


def _yaml_block(spec_id: str, lang: str | None) -> dict:
    c = catalog()
    if spec_id.startswith("pivot:"):
        first, second = (c.ALL[h] for h in spec_id.removeprefix("pivot:").split(">"))
        return {"name": "pivot", "params": {
            "pivot_language": "en",
            "first": {"name": first.name, "params": first.params_for()},
            "second": {"name": second.name, "params": second.params_for()}}}  # fmt: skip
    spec = c.ALL[spec_id]
    return {"name": spec.name, "params": spec.params_for(lang)}


def config_yaml(asr: str, mt: str, tts: str, src: str, tgt: str) -> str:
    import yaml

    cfg = {"source_language": src, "target_language": tgt, "asr": _yaml_block(asr, src),
           "translator": _yaml_block(mt, None), "tts": _yaml_block(tts, tgt)}  # fmt: skip
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def write_config(choice: dict, src: str, tgt: str, path: Path) -> None:
    head = (
        f"# Recommended {src} -> {tgt} on this Mac (docs/benchmark-m1.md), chosen by\n"
        f"# benchmarks/bench.py select from results/bench/. Environment: .venvs/{choice['env']}\n"
        f"#   ASR {choice['asr']} ({choice['asr_metric']} {choice['asr_err']:.1f}), "
        f"MT {choice['mt']} (chrF {choice['chrf']:.1f}), TTS {choice['tts']} "
        f"(round-trip {choice['tts_metric']} {choice['tts_err']:.1f})\n"
        f"#   estimated: {choice['mem_gb']:.1f} GB combined peak, RTF {choice['est_rtf']:.2f}\n"
        f"#   .venvs/{choice['env']}/bin/s2st run in.wav out.wav --config {path.relative_to(ROOT)}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + config_yaml(choice["asr"], choice["mt"], choice["tts"], src, tgt))


def cmd_select(_: argparse.Namespace) -> None:
    """Choose, write and selftest the 72 recommended configs (re-selects after exclusions)."""
    excluded = _exclusions()
    selection = {}
    for src, tgt in DIRECTIONS:
        ex = {tuple(x) for x in excluded.get(f"{src}-{tgt}", [])}
        choice, info = select(src, tgt, ex)
        selection[f"{src}-{tgt}"] = {"choice": choice, **info, "excluded": sorted(ex)}
        path = RECOMMENDED / f"{src}-{tgt}.yaml"
        if choice is None:
            print(f"{src}-{tgt}: no feasible combination ({info})")
            path.unlink(missing_ok=True)
            continue
        write_config(choice, src, tgt, path)
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    selftests = {r["direction"]: r for r in read_jsonl(RESULTS / "selftest.jsonl")}
    for direction, sel in selection.items():
        ch = sel["choice"]
        if not ch:
            continue
        sig = f"{ch['asr']}+{ch['mt']}+{ch['tts']}"
        if selftests.get(direction, {}).get("sig") == sig and selftests[direction]["ok"]:
            continue
        exe = ENVS[ch["env"]] / "bin" / "s2st"
        t = time.time()
        p = subprocess.run([str(exe), "selftest", "--config", str(RECOMMENDED / f"{direction}.yaml")],
                           env=hf_env(), cwd=ROOT, capture_output=True, text=True)  # fmt: skip
        row = {"direction": direction, "sig": sig, "ok": p.returncode == 0, "seconds": time.time() - t,
               "output": (p.stdout + p.stderr)[-2000:]}  # fmt: skip
        from benchmarks.common import append_jsonl

        append_jsonl(RESULTS / "selftest.jsonl", row)
        print(f"selftest {direction}: {'ok' if row['ok'] else 'FAILED'} ({sig})", flush=True)


def _exclusions() -> dict[str, list]:
    path = RESULTS / "exclusions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def e2e_jobs() -> list[tuple[dict, str]]:
    sel = json.loads((RESULTS / "selection.json").read_text())
    jobs = []
    for direction, s in sel.items():
        ch = s["choice"]
        if ch:
            src, tgt = direction.split("-")
            jobs.append(({"stage": "e2e", "src": src, "tgt": tgt, "asr": ch["asr"], "mt": ch["mt"],
                          "tts": ch["tts"], "config": str(RECOMMENDED / f"{direction}.yaml")},
                         ch["env"]))  # fmt: skip
    # Group by model set: identical (ASR, MT, TTS) runs back to back (warm file cache).
    return sorted(jobs, key=lambda j: (j[1], j[0]["asr"], j[0]["mt"], j[0]["tts"], j[0]["src"]))


def cmd_e2e(_: argparse.Namespace) -> None:
    """Run every recommended config; a run that breaks a constraint is excluded and the
    direction re-selected (at most 3 rounds), all recorded in exclusions.json."""
    from benchmarks import analyze

    for _round in range(3):
        cmd_select(_)
        run_jobs(e2e_jobs(), expected=lambda job: N_SPEECH)
        ex, changed = _exclusions(), False
        rs, rws = analyze.runs("e2e"), analyze.rows("e2e")
        for job, _env in e2e_jobs():
            key = job_key(job)
            r, items = rs.get(key), rws.get(key, [])
            rtf = (
                sum(x["total_s"] for x in items) / sum(x["audio_s"] for x in items)
                if items
                else None
            )
            mem = analyze.memory(r)["footprint"]
            bad = (r is None or r["status"] != "ok" or (rtf is not None and rtf >= 1)
                   or (mem is not None and mem > MEMORY_LIMIT_GB))  # fmt: skip
            if bad:
                d = f"{job['src']}-{job['tgt']}"
                ex.setdefault(d, []).append([job["asr"], job["mt"], job["tts"]])
                changed = True
                print(
                    f"e2e {d}: excluded {job['asr']}+{job['mt']}+{job['tts']} "
                    f"(status {r and r['status']}, rtf {rtf}, mem {mem})"
                )
        (RESULTS / "exclusions.json").write_text(json.dumps(ex, indent=2) + "\n")
        if not changed:
            break
    # Judge ASR on the output speech, against the reference translation.
    j = json.loads((RESULTS / "judges.json").read_text())
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    current = {job_key(job) for job, _ in e2e_jobs()}
    for key, items in analyze.rows("e2e").items():
        if key not in current:
            continue
        for r in items:
            if r.get("ref"):
                groups[(f"{r['src']}-{r['tgt']}", r["tgt"])].append(
                    {"item": r["item"], "wav": r["wav"], "ref": r["ref"]}
                )
    jobs = [({"stage": "judge", "asr": j[tgt], "source": f"e2e:{d}", "lang": tgt, "rows": rows}, "bench")
            for (d, tgt), rows in sorted(groups.items()) if tgt in j]  # fmt: skip
    run_jobs(jobs, expected=lambda job: len(job["rows"]))


# --- Phase 3: concurrent ---------------------------------------------------------------------

CONCURRENT_DIRECTIONS = [("en", "fr"), ("fr", "ja"), ("ary", "en"), ("zh", "es")]


def cmd_concurrent(_: argparse.Namespace) -> None:
    c = catalog()
    sel = json.loads((RESULTS / "selection.json").read_text())
    jobs = []
    for src, tgt in CONCURRENT_DIRECTIONS:
        ch = sel[f"{src}-{tgt}"]["choice"]
        if not ch:
            continue
        mt_ids = ch["mt"].removeprefix("pivot:").split(">")
        mlx = [st for st, ids in (("asr", [ch["asr"]]), ("translate", mt_ids), ("tts", [ch["tts"]]))
               if any(c.ALL[i].runtime == "mlx" for i in ids)]  # fmt: skip
        jobs.append(({"stage": "concurrent", "src": src, "tgt": tgt, "asr": ch["asr"], "mt": ch["mt"],
                      "tts": ch["tts"], "config": str(RECOMMENDED / f"{src}-{tgt}.yaml"),
                      "mlx_stages": mlx}, ch["env"]))  # fmt: skip
    run_jobs(jobs, expected=lambda job: 2)


def cmd_baseline(_: argparse.Namespace) -> None:
    """Record the machine state once before the run: free memory, swap, busy processes."""
    from benchmarks.common import append_jsonl
    from benchmarks.measure import package_versions, system_info

    row = {"ts": time.time(), "uptime": subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip(),
           "vm_stat": subprocess.run(["vm_stat"], capture_output=True, text=True).stdout,
           "memory_pressure": subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout.strip(),
           "processes": subprocess.run(["ps", "-Ao", "pcpu=,rss=,comm=", "-m"], capture_output=True,
                                       text=True).stdout.splitlines()[:15],
           **system_info(), "packages": package_versions()}  # fmt: skip
    append_jsonl(RESULTS / "baseline.jsonl", row)
    print(
        f"baseline: available {row['available_bytes'] / 2**30:.1f} GB, swap used "
        f"{row['swap_used_bytes'] / 2**30:.2f} GB, power {row['power_source']}, "
        f"powermode {row['power_mode']}, {row['uptime']}"
    )


def cmd_all(args: argparse.Namespace) -> None:
    """Everything after Phase 0, in order; each step skips work already in the results."""
    cmd_baseline(args)
    for stage in ("asr", "mt", "tts"):
        print(f"=== Phase 1 {stage}", flush=True)
        run_jobs(plan(stage))
    print("=== Phase 1 pivots", flush=True)
    run_jobs(pivot_jobs())
    print("=== Phase 1 TTS round trip (judge ASR)", flush=True)
    cmd_judge(args)
    print("=== Phase 1 COMET", flush=True)
    cmd_comet(args)
    print("=== Phase 2 select + selftest + end to end", flush=True)
    cmd_e2e(args)
    print("=== Phase 3 concurrent", flush=True)
    cmd_concurrent(args)
    print("=== done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in (
        "baseline",
        "verify",
        "verify-habibi",
        "coverage",
        "pilot",
        "estimate",
        "judge",
        "comet",
        "select",
        "e2e",
        "concurrent",
        "all",
    ):
        sub.add_parser(name)
    run = sub.add_parser("run")
    run.add_argument("stage", choices=["asr", "mt", "tts", "pivot"])
    run.add_argument("--only", help="substring filter on the job json")
    args = parser.parse_args()
    {"baseline": cmd_baseline, "verify": cmd_verify, "verify-habibi": cmd_verify_habibi, "coverage": cmd_coverage, "pilot": cmd_pilot, "estimate": cmd_estimate,
     "run": cmd_run, "judge": cmd_judge, "comet": cmd_comet, "select": cmd_select, "e2e": cmd_e2e,
     "concurrent": cmd_concurrent, "all": cmd_all}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
