"""Tests for the C++ c10::Dispatcher ATen control-plane interposer."""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from metaops.cuda_interposer import (
    build_aten_interposer,
    build_cuda_interposer,
    cuda_interposer_env,
    run_with_cuda_interposer,
)


def test_cuda_interposer_env_includes_aten_lib_in_ld_preload(tmp_path: Path) -> None:
    fake_cuda = tmp_path / "libmetaops_cuda.so"
    fake_aten = tmp_path / "libmetaops_aten.so"
    fake_cuda.write_bytes(b"")
    fake_aten.write_bytes(b"")

    env = cuda_interposer_env(
        lib_path=fake_cuda,
        aten_lib_path=fake_aten,
        base_env={"LD_PRELOAD": "/existing/preload.so"},
        control_plane_cpu=False,
    )
    entries = env["LD_PRELOAD"].split(":")
    assert entries == [str(fake_cuda.resolve()), str(fake_aten.resolve()), "/existing/preload.so"]


def _linux_cuda_torch_available() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    if not torch.version.cuda:
        return False
    torch_dir = Path(torch.__file__).resolve().parent
    return (torch_dir / "include/ATen/core/dispatch/Dispatcher.h").is_file() and (
        torch_dir / "lib/libtorch_cpu.so"
    ).is_file()


@pytest.mark.skipif(
    not _linux_cuda_torch_available(),
    reason="Requires Linux with CUDA-built PyTorch C++ headers",
)
def test_aten_dispatcher_control_plane_end_to_end(tmp_path: Path) -> None:
    cuda_inc = Path("/usr/local/cuda/include")
    cuda_so = build_cuda_interposer(
        out_dir=tmp_path,
        cuda_include_dir=cuda_inc if (cuda_inc / "cuda_runtime_api.h").is_file() else None,
    )
    aten_so = build_aten_interposer(out_dir=tmp_path)
    assert aten_so.is_file()

    # Provide virtual libcuda.so.1 so CUDA initialization succeeds on CPU-only nodes.
    driver_dir = tmp_path / "driver"
    driver_dir.mkdir(exist_ok=True)
    libcuda = driver_dir / "libcuda.so.1"
    if not libcuda.exists():
        libcuda.symlink_to(cuda_so)

    extra_env = {
        "LD_LIBRARY_PATH": (
            f"{driver_dir}:{os.environ['LD_LIBRARY_PATH']}"
            if os.environ.get("LD_LIBRARY_PATH")
            else str(driver_dir)
        ),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }

    script = textwrap.dedent(
        """
        import torch
        from metaops.cuda_interposer import get_aten_intercept_count, is_aten_interposer_active

        torch.cuda.init()
        assert is_aten_interposer_active()

        # 1. Core sampler control chain: index_copy_ -> index_select -> ge -> to(int32) -> logical_or
        row = torch.tensor([0], dtype=torch.int64, device="cuda")
        pos = torch.tensor([8], dtype=torch.int64, device="cuda")
        last = torch.tensor([7], dtype=torch.int64, device="cuda")
        desired = torch.tensor([8], dtype=torch.int64, device="cuda")
        last.index_copy_(0, row, desired)
        picked = last.index_select(0, row)
        kept = pos.ge(picked).to(torch.int32)
        nonprod = torch.tensor([6], dtype=torch.int64, device="cuda").ge(picked).to(torch.int32)
        assert picked.cpu().tolist() == [8]
        assert kept.cpu().tolist() == [1]
        assert nonprod.cpu().tolist() == [0]

        valid = torch.tensor([False], dtype=torch.bool, device="cuda")
        fault = torch.tensor([True], dtype=torch.bool, device="cuda")
        assert valid.logical_or(valid).cpu().tolist() == [False]
        assert valid.logical_or(fault).cpu().tolist() == [True]

        # 2. Additional control-plane ops: arange, cumsum, cat, where, nonzero, add_
        seq = torch.arange(0, 6, dtype=torch.int64, device="cuda")
        assert seq.cpu().tolist() == [0, 1, 2, 3, 4, 5]
        assert torch.cumsum(seq, dim=0).cpu().tolist() == [0, 1, 3, 6, 10, 15]
        joined = torch.cat([row, desired], dim=0)
        assert joined.cpu().tolist() == [0, 8]
        selected = torch.where(seq >= 3, seq, torch.zeros_like(seq))
        assert selected.cpu().tolist() == [0, 0, 0, 3, 4, 5]
        nz = (seq >= 4).nonzero().flatten()
        assert nz.cpu().tolist() == [4, 5]
        seq.add_(1)
        assert seq.cpu().tolist() == [1, 2, 3, 4, 5, 6]

        hits_before = get_aten_intercept_count()
        assert hits_before > 0

        # 3. Float and large (>64 KiB) tensors must bypass CPU materialization completely
        flt = torch.empty((16, 16), dtype=torch.float32, device="cuda")
        _ = flt + flt
        big = torch.empty((20000,), dtype=torch.int64, device="cuda")
        _ = big + big
        assert get_aten_intercept_count() == hits_before
        print("ATEN_E2E_PASS", hits_before)
        """
    )

    # Run with Python control-plane fallback explicitly DISABLED so only C++ dispatcher runs.
    res = run_with_cuda_interposer(
        [sys.executable, "-c", script],
        lib_path=cuda_so,
        aten_lib_path=aten_so,
        gpu_profile="h20",
        num_gpus=1,
        control_plane_cpu=False,
        extra_env=extra_env,
        capture_output=True,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "ATEN_E2E_PASS" in res.stdout

    # Run with control_plane_cpu=True and verify sitecustomize skips Python wrappers when C++ shim is active.
    skip_check = textwrap.dedent(
        """
        import torch
        import metaops.control_plane as cp
        from metaops.cuda_interposer import is_aten_interposer_active

        torch.cuda.init()
        assert is_aten_interposer_active()
        assert cp._installed_wrappers is None
        print("SITECUSTOMIZE_SKIP_PASS")
        """
    )
    res2 = run_with_cuda_interposer(
        [sys.executable, "-c", skip_check],
        lib_path=cuda_so,
        aten_lib_path=aten_so,
        gpu_profile="h20",
        num_gpus=1,
        control_plane_cpu=True,
        extra_env=extra_env,
        capture_output=True,
    )
    assert res2.returncode == 0, f"stdout:\n{res2.stdout}\nstderr:\n{res2.stderr}"
    assert "SITECUSTOMIZE_SKIP_PASS" in res2.stdout
