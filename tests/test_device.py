import sys
from types import SimpleNamespace

import pytest

from rag.device import model_load_kwargs, resolve_device


def fake_torch(monkeypatch, available):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available), float16="fp16")
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize(("available", "expected"), [(True, "cuda"), (False, "cpu")])
def test_auto_uses_gpu_only_when_available(monkeypatch, available, expected):
    monkeypatch.setenv("MODEL_DEVICE", "auto")
    fake_torch(monkeypatch, available)
    assert resolve_device() == expected


def test_auto_falls_back_to_cpu_without_torch(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "auto")
    monkeypatch.setitem(sys.modules, "torch", None)
    assert resolve_device() == "cpu"


def test_cpu_can_be_forced_and_keeps_library_defaults(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    fake_torch(monkeypatch, True)
    assert model_load_kwargs() == {}


def test_gpu_loads_half_precision_weights(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cuda")
    fake_torch(monkeypatch, True)
    assert model_load_kwargs() == {"device": "cuda", "model_kwargs": {"dtype": "fp16"}}


def test_forced_gpu_without_gpu_is_an_explicit_error(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cuda")
    fake_torch(monkeypatch, False)
    with pytest.raises(RuntimeError, match="aucun GPU"):
        resolve_device()


def test_unknown_device_is_rejected(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "tpu")
    with pytest.raises(ValueError, match="tpu"):
        resolve_device()
