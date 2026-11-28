"""Run ONE benchmark configuration in this process. bench.py starts one fresh process per job.

    python benchmarks/worker.py '<job json>'

Protocol for every stage:
  1. start the memory sampler; build the backend(s) (cold load, timed);
  2. snapshot memory with the models resident, before any inference;
  3. one warm-up call on the first item, excluded from the results;
  4. every item not yet in results/bench/<stage>.jsonl: timed through s2st.timing.Trace
     (the pipeline's own spans for e2e), appended to the file at once;
  5. one run record (load time, memory, sampler peaks, versions) in <stage>-runs.jsonl.
A rerun skips items already measured, so a crash or a stop loses at most one item.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.catalog import ALL, MLX_CACHE_LIMIT, revision  # noqa: E402
from benchmarks.common import DATA, RESULTS, ROOT, append_jsonl, read_jsonl  # noqa: E402
from benchmarks.measure import MemorySampler, package_versions, system_info  # noqa: E402

from s2st import registry  # noqa: E402
from s2st.audio import load_audio, resample, save_wav  # noqa: E402
from s2st.timing import Trace  # noqa: E402

WAV_DIR = RESULTS / "wav"  # TTS and e2e output speech, kept


def job_key(job: dict[str, Any]) -> str:
    stage = job["stage"]
    if stage == "mt":
        return f"mt|{job['backend']}|{job['src']}-{job['tgt']}"
    if stage in ("e2e", "concurrent"):
        return f"{stage}|{job['asr']}+{job['mt']}+{job['tts']}|{job['src']}-{job['tgt']}"
    if stage == "judge":
        return f"judge|{job['asr']}|{job['source']}|{job['lang']}"
    return f"{stage}|{job['backend']}|{job['lang']}"


# --- items -------------------------------------------------------------------------------------


def speech_items(lang: str, limit: int | None) -> list[dict[str, Any]]:
    rows = [r for r in read_jsonl(DATA / "speech.jsonl") if r["language"] == lang]
    return rows[:limit] if limit else rows


def text_items(n: int) -> list[dict[str, Any]]:
    return read_jsonl(DATA / "text.jsonl")[:n]


def _tokenizer(backend: Any) -> Any:
    """The backend's own tokenizer, if it exposes one (read-only use, for token counts).
    For a pivot, the second hop's (it writes the output)."""
    backend = getattr(backend, "_second", backend)
    for attr in ("_tokenizer", "_processor"):
        tok = getattr(backend, attr, None)
        if tok is not None:
            return getattr(tok, "tokenizer", tok)
    return None


def n_tokens(tok: Any, text: str) -> int | None:
    if tok is None or not text:
        return 0 if tok is not None else None
    try:
        return len(tok(text, add_special_tokens=False)["input_ids"])
    except Exception:  # noqa: BLE001
        return None


# --- building ----------------------------------------------------------------------------------


def pivot_hops(backend_id: str) -> list[str]:
    """'pivot:<first id>><second id>' -> [first id, second id] (both through English)."""
    return backend_id.removeprefix("pivot:").split(">") if backend_id.startswith("pivot:") else []


def build(kind: str, backend_id: str, language: str | None = None, params: dict | None = None):
    if hops := pivot_hops(backend_id):
        first, second = (ALL[h] for h in hops)
        return registry.build("translator", "pivot", pivot_language="en",
                              first={"name": first.name, "params": first.params_for()},
                              second={"name": second.name, "params": second.params_for()})  # fmt: skip
    spec = ALL[backend_id]
    return registry.build(kind, spec.name, **spec.params_for(language))


def models_of(job: dict[str, Any]) -> list[dict[str, Any]]:
    ids = [job.get(k) for k in ("backend", "asr", "mt", "tts") if job.get(k)]
    ids += [h for i in list(ids) for h in pivot_hops(i)]
    out = []
    for backend_id in ids:
        spec = ALL.get(backend_id)
        if spec:
            for m in spec.models:
                out.append({"backend": backend_id, "model": m, "revision": revision(m)})
    return out


# --- stages ------------------------------------------------------------------------------------


def run_asr(job, key, asr, done, out, warm):
    items = speech_items(job["lang"], job.get("limit"))
    lang = job["lang"]
    if warm:
        asr.transcribe(resample(load_audio(items[0]["path"]), asr.sample_rate), language=lang)
    for it in items:
        if it["id"] in done:
            continue
        audio = load_audio(it["path"])
        trace = Trace()
        with trace.span("resample"):
            x = resample(audio, asr.sample_rate)
        with trace.span("asr"):
            t = asr.transcribe(x, language=lang)
        out({"item": it["id"], "times": {"resample": trace.duration_s("resample"),
             "asr": trace.duration_s("asr")}, "audio_s": audio.duration_s,
             "hyp": t.text, "ref": it["text"], "detected": t.language, "out_chars": len(t.text)})  # fmt: skip


def run_mt(job, key, mt, done, out, warm):
    src, tgt = job["src"], job["tgt"]
    items = text_items(job.get("n", 50))
    tok = _tokenizer(mt)
    if warm:
        mt.translate(items[0]["text"][src], src, tgt)
    for it in items:
        if it["id"] in done:
            continue
        text = it["text"][src]
        trace = Trace()
        with trace.span("translate"):
            res = mt.translate(text, src, tgt)
        out({"item": it["id"], "times": {"translate": trace.duration_s("translate")},
             "in_chars": len(text), "in_tokens": n_tokens(tok, text), "out_chars": len(res.text),
             "out_tokens": n_tokens(tok, res.text), "src_text": text, "hyp": res.text,
             "ref": it["text"][tgt]})  # fmt: skip


def run_tts(job, key, tts, done, out, warm):
    lang = job["lang"]
    items = text_items(job.get("n", 20))
    wav_dir = WAV_DIR / "tts" / job["backend"] / lang
    if warm:
        tts.synthesize(items[0]["text"][lang], lang)
    for it in items:
        if it["id"] in done:
            continue
        text = it["text"][lang]
        trace = Trace()
        with trace.span("tts"):
            audio = tts.synthesize(text, lang)
        path = wav_dir / f"{it['id']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(path, audio)
        out({"item": it["id"], "times": {"tts": trace.duration_s("tts")}, "in_chars": len(text),
             "audio_s": audio.duration_s, "sample_rate": audio.sample_rate,
             "wav": str(path.relative_to(ROOT)), "ref": text})  # fmt: skip


def run_judge(job, key, asr, done, out, warm):
    """Transcribe wav files written by an earlier stage (TTS round trip, e2e output)."""
    lang = job["lang"]
    rows = job["rows"]  # [{"item": key-of-source-row, "wav": path, "ref": text}]
    if warm and rows:
        asr.transcribe(resample(load_audio(ROOT / rows[0]["wav"]), asr.sample_rate),
                       language=lang)  # fmt: skip
    for row in rows:
        if row["item"] in done:
            continue
        audio = load_audio(ROOT / row["wav"])
        trace = Trace()
        with trace.span("asr"):
            t = asr.transcribe(resample(audio, asr.sample_rate), language=lang)
        out({"item": row["item"], "times": {"asr": trace.duration_s("asr")},
             "audio_s": audio.duration_s, "hyp": t.text, "ref": row["ref"]})  # fmt: skip


def run_e2e(job, key, pipe, done, out, warm):
    src, tgt = job["src"], job["tgt"]
    items = speech_items(src, job.get("limit"))
    wav_dir = WAV_DIR / "e2e" / f"{src}-{tgt}"
    if warm:
        pipe.run(load_audio(items[0]["path"]))
    for it in items:
        if it["id"] in done:
            continue
        audio = load_audio(it["path"])
        r = pipe.run(audio)
        path = wav_dir / f"{it['id']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(path, r.audio)
        ref = it["references"].get(tgt) if it["source"] == "fleurs" else None
        out({"item": it["id"], "times": {s.name: s.duration_s for s in r.trace.spans},
             "total_s": r.trace.total_s, "audio_s": audio.duration_s, "rtf": r.rtf,
             "out_audio_s": r.audio.duration_s, "transcript": r.transcript.text,
             "src_ref": it["text"], "hyp": r.translation.text, "ref": ref,
             "wav": str(path.relative_to(ROOT))})  # fmt: skip


def run_coverage(job, key, backend, done, out, warm):
    """Probe which of the 9 languages / 72 pairs an adapter accepts (ValueError = no)."""
    from benchmarks.common import CODES

    spec = ALL[job["backend"]]
    if spec.stage == "mt":
        for s in CODES:
            for t in CODES:
                if s == t:
                    continue
                try:
                    backend.translate("", s, t)
                    ok, why = True, ""
                except ValueError as exc:
                    ok, why = False, str(exc)[:200]
                out({"item": f"{s}-{t}", "src": s, "tgt": t, "supported": ok, "why": why})
    else:  # tts: synthesize one short word, really (empty text may skip the check)
        word = {"en": "hello", "fr": "bonjour", "ary": "سلام", "pt": "olá", "ja": "こんにちは",
                "zh": "你好", "it": "ciao", "es": "hola", "ru": "привет"}  # fmt: skip
        for lang in CODES:
            if f"{lang}" in done:
                continue
            try:
                tts = backend if not spec.per_language else build("tts", spec.id, lang)
                audio = tts.synthesize(word[lang], lang)
                ok, why = audio.duration_s > 0, "" if audio.duration_s > 0 else "empty audio"
            except Exception as exc:  # noqa: BLE001 - load errors also mean "not supported"
                ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
            out({"item": lang, "lang": lang, "supported": ok, "why": why})


def run_concurrent(job, key, pipe, done, out, warm):
    """Phase 3: the same files sequentially, then with one worker thread per stage.

    Queues are bounded (maxsize 2) so a fast stage cannot run ahead unboundedly. MLX is not
    thread-safe: every stage whose backend runs on MLX takes one shared lock, so MLX calls
    are serialized while torch / CTranslate2 / ONNX stages overlap with them freely.
    """
    import queue
    import threading

    from s2st.timing import Trace as _Trace

    items = speech_items(job["src"], job.get("limit"))
    audios = [(it["id"], load_audio(it["path"])) for it in items]
    mlx = set(job.get("mlx_stages", []))
    lock = threading.Lock()
    sampler = job["_sampler"]
    if warm:
        pipe.run(audios[0][1])

    def guarded(stage: str, fn, *args, **kw):
        if stage in mlx:
            with lock:
                return fn(*args, **kw)
        return fn(*args, **kw)

    # Sequential pass.
    sampler.reset_peaks()
    t0 = time.perf_counter()
    seq = []
    for item_id, audio in audios:
        a = time.perf_counter()
        r = pipe.run(audio)
        seq.append({"item": item_id, "latency_s": time.perf_counter() - a,
                    "times": {s.name: s.duration_s for s in r.trace.spans}})  # fmt: skip
    seq_wall = time.perf_counter() - t0
    seq_mem = dict(sampler.peaks)

    # Concurrent pass.
    sampler.reset_peaks()
    q1: queue.Queue = queue.Queue(maxsize=2)
    q2: queue.Queue = queue.Queue(maxsize=2)
    results: dict[str, dict] = {}
    errors: list[str] = []

    def asr_worker():
        for item_id, audio in audios:
            start = time.perf_counter()
            tr = _Trace()
            with tr.span("asr"):
                x = resample(audio, pipe.asr.sample_rate)
                t = guarded("asr", pipe.asr.transcribe, x, language=pipe.source_language)
            q1.put((item_id, start, t, tr.duration_s("asr")))
        q1.put(None)

    def mt_worker():
        while (msg := q1.get()) is not None:
            item_id, start, t, asr_s = msg
            a = time.perf_counter()
            tr = guarded("translate", pipe.translator.translate, t.text, t.language,
                         pipe.target_language)  # fmt: skip
            q2.put((item_id, start, tr, asr_s, time.perf_counter() - a))
        q2.put(None)

    def tts_worker():
        while (msg := q2.get()) is not None:
            item_id, start, tr, asr_s, mt_s = msg
            a = time.perf_counter()
            guarded("tts", pipe.tts.synthesize, tr.text, pipe.target_language)
            end = time.perf_counter()
            results[item_id] = {"latency_s": end - start, "times": {"asr": asr_s,
                                "translate": mt_s, "tts": end - a}}  # fmt: skip

    def wrap(fn):
        def run():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")
                q1.put(None)
                q2.put(None)

        return run

    t0 = time.perf_counter()
    threads = [threading.Thread(target=wrap(f)) for f in (asr_worker, mt_worker, tts_worker)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    conc_wall = time.perf_counter() - t0
    conc_mem = dict(sampler.peaks)
    for mode, wall, mem, per in (("sequential", seq_wall, seq_mem, {r["item"]: r for r in seq}),
                                 ("concurrent", conc_wall, conc_mem, results)):  # fmt: skip
        out({"item": mode, "mode": mode, "n_files": len(per), "wall_s": wall,
             "files_per_min": 60 * len(per) / wall if wall else None,
             "latencies": [per[i]["latency_s"] for i, _ in audios if i in per],
             "per_file": per, "peak": mem, "errors": errors if mode == "concurrent" else [],
             "mlx_serialized": sorted(mlx)})  # fmt: skip


STAGES = {"asr": run_asr, "mt": run_mt, "tts": run_tts, "judge": run_judge, "e2e": run_e2e,
          "coverage": run_coverage, "concurrent": run_concurrent}  # fmt: skip


def cap_mlx_cache(job: dict[str, Any]) -> int | None:
    """Apply the harness MLX cache cap unless a backend of this job opts out."""
    ids = [job.get(k) for k in ("backend", "asr", "mt", "tts") if job.get(k)]
    if any(i in ALL and not ALL[i].mlx_cache_cap for i in ids) or job.get("mlx_uncapped"):
        return None
    try:
        import mlx.core as mx
    except ImportError:
        return None
    mx.set_cache_limit(MLX_CACHE_LIMIT)
    return MLX_CACHE_LIMIT


def main(job: dict[str, Any]) -> int:
    stage, key = job["stage"], job_key(job)
    mlx_cap = cap_mlx_cache(job)
    results, runs = RESULTS / f"{stage}.jsonl", RESULTS / f"{stage}-runs.jsonl"
    done = {r["item"] for r in read_jsonl(results) if r.get("key") == key}
    sampler = MemorySampler()
    run: dict[str, Any] = {}
    job = dict(job)
    sampler.on_abort = lambda report: append_jsonl(runs, {
        **run, "status": "aborted-memory", "finished": time.time(), "mem_run": report})  # fmt: skip
    sampler.start()
    before = sampler.snapshot()
    run |= {"key": key, "job": {k: v for k, v in job.items() if k not in ("rows", "_sampler")},
                           "started": time.time(), "resumed_items": len(done),
                           "system": system_info(), "packages": package_versions(),
                           "models": models_of(job), "mem_before_load": before,
            "mlx_cache_limit": mlx_cap}  # fmt: skip
    run["mem_load_peak"] = {}
    status = "ok"
    try:
        t0 = time.perf_counter()
        if stage in ("e2e", "concurrent"):
            from s2st.config import load_config
            from s2st.pipeline import CascadePipeline

            # The recommended YAML itself, exactly as a user would run it.
            backend = CascadePipeline.from_config(load_config(job["config"]))
        elif stage == "judge":
            backend = build("asr", job["asr"])
        elif stage == "coverage":
            spec = ALL[job["backend"]]
            kind = {"mt": "translator"}.get(spec.stage, spec.stage)
            backend = None if spec.per_language else build(kind, spec.id)  # per-language: in loop
        else:
            kind = {"mt": "translator"}.get(stage, stage)
            backend = build(kind, job["backend"], job.get("lang") or job.get("tgt"))
        run["load_s"] = time.perf_counter() - t0
        run["mem_loaded"] = sampler.snapshot()
        run["mem_load_peak"] = dict(sampler.peaks)
        sampler.reset_peaks()

        n = 0

        def out(row: dict[str, Any]) -> None:
            nonlocal n
            append_jsonl(results, {"key": key, "stage": stage, **{k: job[k] for k in
                         ("backend", "asr", "mt", "tts", "lang", "src", "tgt", "source")
                         if k in job}, **row, "mem": sampler.snapshot(), "ts": time.time()})  # fmt: skip
            n += 1

        job["_sampler"] = sampler
        STAGES[stage](job, key, backend, done, out, warm=stage != "coverage")
        run["n_items"] = n
    except Exception as exc:  # noqa: BLE001 - recorded, the orchestrator moves on
        status = "error"
        run["error"] = f"{type(exc).__name__}: {exc}"
        run["traceback"] = traceback.format_exc()[-4000:]
    run.update({"status": status, "finished": time.time(), "mem_run": sampler.stop()})
    append_jsonl(runs, run)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(json.loads(sys.argv[1])))
