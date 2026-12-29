"""Tests for the pluggable external CUDA kernel launch hook ABI."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from metaops.cuda_interposer import (
    build_cuda_interposer,
    find_csrc_dir,
    run_with_cuda_interposer,
)

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="libmetaops_cuda.so targets Linux ELF LD_PRELOAD",
)

_PLUGIN_SOURCE = r"""
#include <stdint.h>
#include <string.h>
#include "metaops_cuda.h"

void metaops_on_kernel_launch(const MetaOpsKernelLaunchContext *ctx) {
    if (!ctx || ctx->abi_version != METAOPS_KERNEL_HOOK_ABI_VERSION || !ctx->args) {
        return;
    }
    if (!ctx->kernel_name || strcmp(ctx->kernel_name, "custom_placeholder_kernel") != 0) {
        return;
    }
    void *out_ptr = *(void **)ctx->args[0];
    void *large_ptr = *(void **)ctx->args[1];
    int32_t *status_ptr = *(int32_t **)ctx->args[2];
    uint32_t count = ctx->grid_x;
    size_t out_bytes = (size_t)count * sizeof(int32_t);

    int out_ok = ctx->is_backed_ptr(out_ptr, out_bytes);
    int large_ok = ctx->is_backed_ptr(large_ptr, sizeof(int32_t));
    int null_ok = ctx->is_backed_ptr(NULL, sizeof(int32_t));

    if (out_ok) {
        int32_t *out = (int32_t *)out_ptr;
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = 100 + (int32_t)i;
        }
    }
    if (ctx->is_backed_ptr(status_ptr, 3 * sizeof(int32_t))) {
        status_ptr[0] = out_ok;
        status_ptr[1] = large_ok;
        status_ptr[2] = null_ok;
    }
}
"""


def _build_plugin(tmp_path: Path) -> Path:
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    assert cc, "C compiler required to build kernel hook test plugin"
    src = tmp_path / "sample_kernel_hook.c"
    out = tmp_path / "libsample_kernel_hook.so"
    src.write_text(_PLUGIN_SOURCE, encoding="utf-8")
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", "-I", str(find_csrc_dir()), str(src), "-o", str(out)],
        check=True,
    )
    return out


def test_external_kernel_hook_plugin_via_env(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path / "shim")
    plugin = _build_plugin(tmp_path)

    probe = """
import ctypes

lib = ctypes.CDLL(None)

class Dim3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]

out_dev = ctypes.c_void_p()
large_dev = ctypes.c_void_p()
status_dev = ctypes.c_void_p()
assert lib.cudaMalloc(ctypes.byref(out_dev), ctypes.c_size_t(64)) == 0
assert lib.cudaMalloc(ctypes.byref(large_dev), ctypes.c_size_t(8 * 1024 * 1024)) == 0
assert lib.cudaMalloc(ctypes.byref(status_dev), ctypes.c_size_t(64)) == 0

func_handle = ctypes.c_void_p(0x123456)
lib.__cudaRegisterFunction(None, func_handle, b"custom_placeholder_kernel", b"custom_placeholder_kernel", 0, None, None, None, None, None)

arg0 = ctypes.c_void_p(out_dev.value)
arg1 = ctypes.c_void_p(large_dev.value)
arg2 = ctypes.c_void_p(status_dev.value)
args = (ctypes.c_void_p * 3)(ctypes.addressof(arg0), ctypes.addressof(arg1), ctypes.addressof(arg2))

assert lib.cudaLaunchKernel(func_handle, Dim3(4, 1, 1), Dim3(32, 1, 1), args, ctypes.c_size_t(0), None) == 0

out_host = (ctypes.c_int32 * 4)()
status_host = (ctypes.c_int32 * 3)()
assert lib.cudaMemcpy(out_host, out_dev, ctypes.c_size_t(16), 2) == 0
assert lib.cudaMemcpy(status_host, status_dev, ctypes.c_size_t(12), 2) == 0
assert list(out_host) == [100, 101, 102, 103], list(out_host)
assert list(status_host) == [1, 0, 0], list(status_host)
assert lib.cudaFree(out_dev) == 0
assert lib.cudaFree(large_dev) == 0
assert lib.cudaFree(status_dev) == 0
"""
    res = run_with_cuda_interposer(
        [sys.executable, "-c", probe],
        lib_path=so,
        kernel_hook_lib=plugin,
        control_plane_cpu=False,
        capture_output=True,
    )
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"


def test_programmatic_kernel_launch_hook_registration(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path / "shim")
    lib = ctypes.CDLL(str(so))

    class Dim3(ctypes.Structure):
        _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]

    class LaunchCtx(ctypes.Structure):
        _fields_ = [
            ("abi_version", ctypes.c_uint32),
            ("kernel_name", ctypes.c_char_p),
            ("func", ctypes.c_void_p),
            ("grid_x", ctypes.c_uint32),
            ("grid_y", ctypes.c_uint32),
            ("grid_z", ctypes.c_uint32),
            ("block_x", ctypes.c_uint32),
            ("block_y", ctypes.c_uint32),
            ("block_z", ctypes.c_uint32),
            ("shared_mem_bytes", ctypes.c_size_t),
            ("args", ctypes.POINTER(ctypes.c_void_p)),
            ("stream", ctypes.c_void_p),
            ("is_backed_ptr", ctypes.c_void_p),
        ]

    seen: list[tuple[int, int, int]] = []
    HOOK_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(LaunchCtx))

    @HOOK_TYPE
    def on_launch(ctx_ptr):
        ctx = ctx_ptr.contents
        seen.append((ctx.abi_version, ctx.grid_x, ctx.block_x))

    lib.metaops_cuda_set_kernel_launch_hook.argtypes = [HOOK_TYPE]
    lib.metaops_cuda_set_kernel_launch_hook.restype = None
    lib.metaops_cuda_set_kernel_launch_hook(on_launch)
    try:
        assert lib.cudaLaunchKernel(None, Dim3(3, 1, 1), Dim3(64, 1, 1), None, ctypes.c_size_t(0), None) == 0
        assert seen == [(1, 3, 64)]
    finally:
        lib.metaops_cuda_set_kernel_launch_hook(HOOK_TYPE(0))
