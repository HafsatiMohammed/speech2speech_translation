"""Command line entry point: `s2st run`, `s2st selftest`, `s2st stream`, `s2st gui`."""

from __future__ import annotations

import argparse
import sys

from s2st.audio import load_audio, save_wav, tone
from s2st.config import load_config
from s2st.pipeline import CascadePipeline, PipelineResult


def _report(result: PipelineResult) -> str:
    lines = [
        f"transcript   [{result.transcript.language}] {result.transcript.text}",
        f"translation  [{result.translation.target_language}] {result.translation.text}",
        "",
        f"{'stage':<12}{'seconds':>10}{'share':>8}",
    ]
    total = result.trace.total_s or float("nan")
    for span in result.trace.spans:
        lines.append(f"{span.name:<12}{span.duration_s:>10.4f}{span.duration_s / total:>8.0%}")
    lines += [
        f"{'total':<12}{result.trace.total_s:>10.4f}",
        "",
        f"input {result.input_duration_s:.2f} s -> output {result.audio.duration_s:.2f} s, "
        f"RTF {result.rtf:.3f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="s2st", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="translate an audio file offline")
    run.add_argument("input", help="input audio file (wav, flac, ...)")
    run.add_argument("output", help="output wav file")
    run.add_argument("--config", required=True, help="pipeline YAML config")

    selftest = sub.add_parser("selftest", help="run the pipeline on synthetic audio, no files")
    selftest.add_argument("--config", required=True, help="pipeline YAML config")
    selftest.add_argument("--seconds", type=float, default=4.0)

    from s2st.streaming import cli as streaming_cli

    streaming_cli.add_parser(sub)
    gui = sub.add_parser("gui", help="desktop app: live streaming translation")
    gui.add_argument("--configs", default=None, help="directory of pipeline configs (one per pair)")
    gui.add_argument(
        "--simulation", action="store_true", help="start with the fake models selected"
    )

    args = parser.parse_args(argv)
    if args.command == "stream":
        return streaming_cli.run(args)
    if args.command == "gui":
        from s2st.gui.app import main as gui_main

        return gui_main(configs=args.configs, simulation=args.simulation)

    pipeline = CascadePipeline.from_config(load_config(args.config))

    if args.command == "run":
        result = pipeline.run(load_audio(args.input))
        save_wav(args.output, result.audio)
    else:
        result = pipeline.run(tone(args.seconds))

    print(_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
