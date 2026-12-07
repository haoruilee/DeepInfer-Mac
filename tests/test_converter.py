"""Converter worker failures must wake the ordered writer, preserving resumable progress."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from deepinfer_mac.convert.remote import Converter


def converter(tmp_path, monkeypatch, workers=2, n=8):
    c = Converter.__new__(Converter)
    c.workers, c.done, c.bytes_in, c.t0, c.out = workers, set(), 0, time.time(), tmp_path
    c.write_meta = lambda: None
    c.tasks = lambda: [(str(i), "fake", i) for i in range(n)]
    c.download = lambda kind, payload: [np.array([payload])]
    c.written = []

    def write(tid, kind, payload, data):
        assert data[0][0] == payload
        c.written.append(tid)
        c.done.add(tid)

    c.write = write
    monkeypatch.setattr("deepinfer_mac.convert.remote.shutil.disk_usage", lambda _: SimpleNamespace(free=100e9))
    return c


def run_in_thread(c):
    errors = []

    def run():
        try:
            c.run()
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, errors


def test_failed_download_wakes_writer_and_can_resume(tmp_path, monkeypatch):
    c = converter(tmp_path, monkeypatch, workers=1)
    download = c.download

    def fail(kind, payload):
        if payload == 3:
            raise OSError("injected network error")
        return download(kind, payload)

    c.download = fail
    th, errors = run_in_thread(c)
    th.join(3)
    assert not th.is_alive(), "ordered writer hung after download worker failed"
    assert len(errors) == 1 and "task 3" in str(errors[0])
    assert isinstance(errors[0].__cause__, OSError)
    assert c.written == [str(i) for i in range(len(c.written))]
    assert "3" not in c.done
    c.download = download
    c.run()
    assert c.written == [str(i) for i in range(8)]


def test_later_failure_does_not_wait_for_slow_head(tmp_path, monkeypatch):
    c = converter(tmp_path, monkeypatch)
    gate, started = threading.Event(), threading.Event()

    def download(kind, payload):
        if payload == 0:
            started.set()
            assert gate.wait(5)
            return [np.array([0])]
        assert started.wait(3)
        raise OSError("later task failed")

    c.download = download
    th, errors = run_in_thread(c)
    try:
        th.join(3)
        assert not th.is_alive(), "writer waited for an unrelated blocked download"
        assert errors and "task 1" in str(errors[0])
        assert c.written == []
    finally:
        gate.set()


def test_out_of_order_downloads_are_written_in_order(tmp_path, monkeypatch):
    c = converter(tmp_path, monkeypatch)
    later = threading.Event()

    def download(kind, payload):
        if payload == 0:
            assert later.wait(3)
        else:
            later.set()
        return [np.array([payload])]

    c.download = download
    c.run()
    assert c.written == [str(i) for i in range(8)]


def test_write_failure_cancels_read_ahead(tmp_path, monkeypatch):
    c = converter(tmp_path, monkeypatch, n=100)
    downloaded = []

    def download(kind, payload):
        downloaded.append(payload)
        return [np.array([payload])]

    def write(*args):
        raise OSError("disk full")

    c.download, c.write = download, write
    with pytest.raises(OSError, match="disk full"):
        c.run()
    assert len(downloaded) < 100  # workers cannot drain the queue after the writer exits


def test_zero_workers_rejected(tmp_path, monkeypatch):
    c = converter(tmp_path, monkeypatch, workers=0)
    with pytest.raises(ValueError, match="workers"):
        c.run()
