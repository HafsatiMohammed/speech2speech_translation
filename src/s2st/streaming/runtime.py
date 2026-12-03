"""Which model calls may run at the same time.

Each worker owns its backend, so a backend is never called from two threads.
Different backends do run concurrently (that is the point of the pipeline),
with one exception: MLX models share one Metal command queue, and two
threads running MLX inference at once abort the process (see
backends/mlx_stt.py). Every backend that runs on MLX therefore shares one
process-wide lock. Everything else gets a lock of its own, which is never
contended and costs nothing.
"""

from __future__ import annotations

import threading

MLX_LOCK = threading.Lock()

_MLX_MODULES = ("s2st.backends.mlx_", "s2st.backends.lightning_whisper_mlx")


def uses_mlx(backend: object) -> bool:
    module = type(backend).__module__
    if module.startswith(_MLX_MODULES):
        return True
    if module == "s2st.backends.pivot":  # composes two translators: MLX if either is
        return any(
            uses_mlx(getattr(backend, a, None)) for a in ("_first", "_second", "first", "second")
        )
    return bool(getattr(backend, "uses_mlx", False))


def lock_for(backend: object) -> threading.Lock:
    return MLX_LOCK if uses_mlx(backend) else threading.Lock()
