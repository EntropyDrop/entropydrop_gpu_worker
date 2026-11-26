"""Verify task_render_to_uv publishes terminal completion markers without loading GPU weights."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

import intermediate_cache


def _load_render_to_uv_namespace(
    *,
    cancelled: bool = False,
    missing_input: bool = False,
    infer_error: Exception | None = None,
    will_retry: bool = False,
    cache_dir: str | None = None,
):
    tree = ast.parse((Path(__file__).parents[1] / "worker_tasks.py").read_text())
    wanted = {
        "render_to_uv_done_key",
        "mark_render_to_uv_done",
        "task_render_to_uv",
    }
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]

    class FakeS3OperationAbortedError(Exception):
        pass

    class FakeS3ObjectNotFoundError(Exception):
        pass

    redis_store: dict[str, tuple[str, int | None]] = {}
    reports: list[tuple[str, str, dict]] = []
    s3_downloads: list[str] = []

    class FakeRedis:
        def set(self, key, value, ex=None):
            redis_store[key] = (value, ex)

    def ensure_active(log_id):
        if cancelled:
            raise FakeS3OperationAbortedError(f"{log_id} cancelled")

    def fake_download(source, is_public, abort_if=None):
        s3_downloads.append(source)
        if missing_input:
            raise FakeS3ObjectNotFoundError(f"missing {source}")
        return b"combined-render"

    def fake_infer(raw):
        if infer_error is not None:
            raise infer_error
        return b"skin-png"

    fake_os = SimpleNamespace(
        getenv=lambda key, default="": (
            cache_dir
            if key == "LOCAL_INTERMEDIATE_CACHE_DIR" and cache_dir is not None
            else (default if key == "LOCAL_INTERMEDIATE_CACHE_DIR" else os.getenv(key, default))
        )
    )

    namespace = dict(
        os=fake_os,
        time=time,
        json=json,
        RENDER_TO_UV_DONE_KEY_PREFIX="generation:render_to_uv:done:",
        RENDER_TO_UV_DONE_TTL_SECONDS=86400,
        redis_conn=FakeRedis(),
        is_generation_cancelled=lambda log_id: cancelled,
        ensure_generation_active=ensure_active,
        report_status=lambda log_id, status, **kwargs: reports.append((log_id, status, kwargs)),
        download_from_s3=fake_download,
        upload_to_s3=lambda *args, **kwargs: None,
        get_last_s3_route=lambda: "http://127.0.0.1:19100",
        read_intermediate_cache=intermediate_cache.read_intermediate_cache,
        delete_intermediate_cache=intermediate_cache.delete_intermediate_cache,
        init_dense_uv_pipeline=lambda *args: SimpleNamespace(infer_png=fake_infer),
        S3OperationAbortedError=FakeS3OperationAbortedError,
        S3ObjectNotFoundError=FakeS3ObjectNotFoundError,
        current_job_will_retry=lambda: will_retry,
        _s3_downloads=s3_downloads,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "worker_tasks.py", "exec"), namespace)
    return namespace, redis_store, reports


def test_task_render_to_uv_marks_done_on_success():
    ns, store, reports = _load_render_to_uv_namespace()
    ns["task_render_to_uv"](
        "skin-ok", True, "intermediate.png", "image/png", "SKING_DDJ_v131", "p.pt", "m"
    )
    assert reports[-1][1] == "success"
    assert store == {"generation:render_to_uv:done:skin-ok": ("success", 86400)}


def test_task_render_to_uv_marks_done_on_cancellation():
    ns, store, reports = _load_render_to_uv_namespace(cancelled=True)
    ns["task_render_to_uv"](
        "skin-cancel", True, "intermediate.png", "image/png", "SKING_DDJ_v131", "p.pt", "m"
    )
    assert reports == []
    assert store == {"generation:render_to_uv:done:skin-cancel": ("cancelled", 86400)}


def test_task_render_to_uv_marks_done_on_missing_input():
    ns, store, reports = _load_render_to_uv_namespace(missing_input=True)
    ns["task_render_to_uv"](
        "skin-missing", True, "intermediate.png", "image/png", "SKING_DDJ_v131", "p.pt", "m"
    )
    assert reports[-1][1] == "failed"
    assert store == {"generation:render_to_uv:done:skin-missing": ("failed", 86400)}


def test_task_render_to_uv_does_not_mark_done_while_retrying():
    ns, store, reports = _load_render_to_uv_namespace(
        infer_error=RuntimeError("transient CUDA blip"),
        will_retry=True,
    )
    with pytest.raises(RuntimeError, match="transient CUDA blip"):
        ns["task_render_to_uv"](
            "skin-retry", True, "intermediate.png", "image/png", "SKING_DDJ_v131", "p.pt", "m"
        )
    assert reports[-1][1] == "processing_skin"
    assert store == {}


def test_task_render_to_uv_marks_done_on_terminal_failure():
    ns, store, reports = _load_render_to_uv_namespace(
        infer_error=RuntimeError("fatal inference error"),
        will_retry=False,
    )
    with pytest.raises(RuntimeError, match="fatal inference error"):
        ns["task_render_to_uv"](
            "skin-fail", True, "intermediate.png", "image/png", "SKING_DDJ_v131", "p.pt", "m"
        )
    assert reports[-1][1] == "failed"
    assert store == {"generation:render_to_uv:done:skin-fail": ("failed", 86400)}


def test_task_render_to_uv_uses_local_intermediate_cache_and_cleans_up(
    tmp_path, capsys
):
    png_bytes = intermediate_cache.PNG_SIGNATURE + b"cached-render-payload"
    cached = intermediate_cache.write_intermediate_cache(
        tmp_path, "real_to_render_intermediate/skin-cached.png", True, png_bytes
    )
    assert cached is not None and cached.exists()

    ns, store, reports = _load_render_to_uv_namespace(cache_dir=str(tmp_path))
    ns["task_render_to_uv"](
        "skin-cached",
        True,
        "real_to_render_intermediate/skin-cached.png",
        "image/png",
        "SKING_DDJ_v131",
        "p.pt",
        "m",
    )

    assert ns["_s3_downloads"] == []
    assert not cached.exists()
    assert reports[-1][1] == "success"
    assert store == {"generation:render_to_uv:done:skin-cached": ("success", 86400)}

    out = capsys.readouterr().out.strip().splitlines()
    timing = json.loads(out[-1])
    assert timing["event"] == "render_to_uv_timing"
    assert timing["source_mode"] == "local_cache"
    assert timing["download_route"] == "local_cache"
    assert timing["upload_route"] == "http://127.0.0.1:19100"


def test_task_render_to_uv_keeps_local_cache_when_retrying(tmp_path):
    png_bytes = intermediate_cache.PNG_SIGNATURE + b"cached-render-retry"
    cached = intermediate_cache.write_intermediate_cache(
        tmp_path, "real_to_render_intermediate/skin-retry-cache.png", True, png_bytes
    )
    assert cached is not None and cached.exists()

    ns, _, _ = _load_render_to_uv_namespace(
        infer_error=RuntimeError("transient"),
        will_retry=True,
        cache_dir=str(tmp_path),
    )
    with pytest.raises(RuntimeError, match="transient"):
        ns["task_render_to_uv"](
            "skin-retry-cache",
            True,
            "real_to_render_intermediate/skin-retry-cache.png",
            "image/png",
            "SKING_DDJ_v131",
            "p.pt",
            "m",
        )
    assert ns["_s3_downloads"] == []
    assert cached.exists()
