"""Keep the suite on one device unless a test asks for the GPU.

Most tests compare against a float32 transformers reference on the CPU and
feed CPU input ids straight into the model. On a Mac the engine would pick
MPS on its own, so those tests would measure the device difference instead
of the logic they are about. Tests marked ``mps`` opt back in.
"""

from __future__ import annotations

import pytest
import torch


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


@pytest.fixture(autouse=True)
def _default_to_cpu(request, monkeypatch):
    if request.node.get_closest_marker("mps") is not None:
        if not _mps_available():
            pytest.skip("needs an Apple GPU")
        return
    monkeypatch.setattr("flowllm.hardware._auto_device", lambda: "cpu")
