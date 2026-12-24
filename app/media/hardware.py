"""Hardware capability and acceleration backends for Project YT.

The module distinguishes advertised hardware from what the current Termux
process can actually use. Android's public NNAPI C API is probed directly
from the native bionic runtime; no root or APK bridge is required.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .. import config


def _run(args: list[str], timeout: float = 10.0) -> str:
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def _getprop(name: str) -> str:
    return _run(["getprop", name], 3.0).strip()


def system() -> dict[str, Any]:
    return {
        "model": _getprop("ro.product.model"),
        "device": _getprop("ro.product.device"),
        "platform": _getprop("ro.board.platform"),
        "soc_manufacturer": _getprop("ro.soc.manufacturer"),
        "soc_model": _getprop("ro.soc.model"),
        "android": _getprop("ro.build.version.release"),
        "sdk": _getprop("ro.build.version.sdk"),
        "hardware": _getprop("ro.hardware"),
    }


def _ffmpeg_lines(kind: str) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", kind]
    return _run(cmd, 12.0).splitlines()


def media_codecs() -> dict[str, list[str]]:
    enc = []
    dec = []
    for line in _ffmpeg_lines("-encoders"):
        m = re.search(r"\s([a-z0-9_]+_mediacodec)\s", line)
        if m:
            enc.append(m.group(1))
    for line in _ffmpeg_lines("-decoders"):
        m = re.search(r"\s([a-z0-9_]+_mediacodec)\s", line)
        if m:
            dec.append(m.group(1))
    return {"encoders": sorted(set(enc)), "decoders": sorted(set(dec))}


def vulkan() -> dict[str, Any]:
    out = _run(["vulkaninfo", "--summary"], 15.0)
    name = ""
    driver = ""
    device_type = ""
    vendor_id = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("deviceName"):
            name = s.split("=", 1)[-1].strip()
        elif s.startswith("driverName"):
            driver = s.split("=", 1)[-1].strip()
        elif s.startswith("deviceType"):
            device_type = s.split("=", 1)[-1].strip()
        elif s.startswith("vendorID"):
            vendor_id = s.split("=", 1)[-1].strip()
    ok = bool(name)
    hw_gpu = ok and "CPU" not in device_type.upper() and "LLVMPIPE" not in name.upper()
    return {
        "available": ok,
        "device_name": name,
        "driver": driver,
        "device_type": device_type,
        "vendor_id": vendor_id,
        "hardware_gpu": hw_gpu,
        "note": ("Termux is currently seeing a software Vulkan device."
                 if ok and not hw_gpu else ""),
    }


def _cl_info(lib: ctypes.CDLL) -> dict[str, Any]:
    v = ctypes.c_void_p
    u = ctypes.c_uint
    lib.clGetPlatformIDs.argtypes = [u, ctypes.POINTER(v), ctypes.POINTER(u)]
    lib.clGetPlatformIDs.restype = ctypes.c_int
    n = u()
    rc = lib.clGetPlatformIDs(0, None, ctypes.byref(n))
    result: dict[str, Any] = {"return_code": int(rc), "platforms": []}
    if rc != 0 or not n.value:
        return result
    arr = (v * n.value)()
    rc = lib.clGetPlatformIDs(n, arr, None)
    result["return_code"] = int(rc)
    lib.clGetPlatformInfo.argtypes = [
        v, u, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.clGetPlatformInfo.restype = ctypes.c_int
    for pid in arr:
        item: dict[str, str] = {}
        for key, code in (("name", 0x0902), ("vendor", 0x0903),
                          ("version", 0x0901)):
            size = ctypes.c_size_t()
            lib.clGetPlatformInfo(pid, code, 0, None, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            lib.clGetPlatformInfo(pid, code, size, buf, None)
            item[key] = buf.value.decode(errors="replace")
        result["platforms"].append(item)
    return result
def opencl() -> dict[str, Any]:
    """Probe both the normal loader and Android's vendor implementation."""
    result: dict[str, Any] = {"library": False, "platforms": [],
                               "vendor_library": False, "vendor_access": "unknown"}
    try:
        lib = ctypes.CDLL("libOpenCL.so")
        result["library"] = True
        result["loader"] = _cl_info(lib)
        if result["loader"]["platforms"]:
            result["platforms"] = result["loader"]["platforms"]
    except OSError as exc:
        result["loader_error"] = str(exc)
    vendor = "/vendor/lib64/libOpenCL.so"
    if os.path.exists(vendor):
        result["vendor_library"] = True
        try:
            lib = ctypes.CDLL(vendor)
            result["vendor_access"] = "loaded"
            direct = _cl_info(lib)
            result["vendor_platforms"] = direct["platforms"]
        except OSError as exc:
            result["vendor_access"] = "blocked_by_android_namespace"
            result["vendor_error"] = str(exc)
    result["usable"] = bool(result["platforms"])
    return result


class _OperandType(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int32),
        ("dimensionCount", ctypes.c_uint32),
        ("dimensions", ctypes.POINTER(ctypes.c_uint32)),
        ("scale", ctypes.c_float),
        ("zeroPoint", ctypes.c_int32),
    ]


_TENSOR_FLOAT32 = 3
_ADD = 0
_FUSED_NONE = 0
_ACCELERATOR = 4


def _nnapi_lib() -> ctypes.CDLL | None:
    for path in ("libneuralnetworks.so",
                 "/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so"):
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def nnapi_devices() -> list[dict[str, Any]]:
    lib = _nnapi_lib()
    if lib is None:
        return []
    u32 = ctypes.c_uint32
    dev = ctypes.c_void_p
    lib.ANeuralNetworks_getDeviceCount.argtypes = [ctypes.POINTER(u32)]
    lib.ANeuralNetworks_getDeviceCount.restype = ctypes.c_int
    n = u32()
    rc = lib.ANeuralNetworks_getDeviceCount(ctypes.byref(n))
    if rc != 0:
        return []
    lib.ANeuralNetworks_getDevice.argtypes = [u32, ctypes.POINTER(dev)]
    lib.ANeuralNetworks_getDevice.restype = ctypes.c_int
    devices: list[dict[str, Any]] = []
    for i in range(n.value):
        d = dev()
        if lib.ANeuralNetworks_getDevice(i, ctypes.byref(d)) != 0:
            continue
        item: dict[str, Any] = {"index": i}
        for key, fn in (("name", "ANeuralNetworksDevice_getName"),
                        ("version", "ANeuralNetworksDevice_getVersion")):
            try:
                f = getattr(lib, fn)
                f.argtypes = [dev, ctypes.POINTER(ctypes.c_char_p)]
                f.restype = ctypes.c_int
                out = ctypes.c_char_p()
                if f(d, ctypes.byref(out)) == 0 and out.value:
                    item[key] = out.value.decode(errors="replace")
            except AttributeError:
                pass
        try:
            f = lib.ANeuralNetworksDevice_getType
            f.argtypes = [dev, ctypes.POINTER(ctypes.c_int32)]
            f.restype = ctypes.c_int
            val = ctypes.c_int32()
            if f(d, ctypes.byref(val)) == 0:
                item["type"] = int(val.value)
        except AttributeError:
            pass
        try:
            f = lib.ANeuralNetworksDevice_getFeatureLevel
            f.argtypes = [dev, ctypes.POINTER(ctypes.c_int64)]
            f.restype = ctypes.c_int
            val = ctypes.c_int64()
            if f(d, ctypes.byref(val)) == 0:
                item["feature_level"] = int(val.value)
        except AttributeError:
            pass
        item["accelerator"] = item.get("type") == _ACCELERATOR
        item["_ptr"] = int(d.value or 0)
        devices.append(item)
    return devices
def _bind_nnapi(lib: ctypes.CDLL) -> None:
    p = ctypes.c_void_p
    u32 = ctypes.c_uint32
    for name, args, restype in [
        ("ANeuralNetworksModel_create", [ctypes.POINTER(p)], ctypes.c_int),
        ("ANeuralNetworksModel_addOperand", [p, ctypes.POINTER(_OperandType)], ctypes.c_int),
        ("ANeuralNetworksModel_setOperandValue",
         [p, u32, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        ("ANeuralNetworksModel_addOperation",
         [p, ctypes.c_int32, u32, ctypes.POINTER(u32), u32, ctypes.POINTER(u32)],
         ctypes.c_int),
        ("ANeuralNetworksModel_identifyInputsAndOutputs",
         [p, u32, ctypes.POINTER(u32), u32, ctypes.POINTER(u32)], ctypes.c_int),
        ("ANeuralNetworksModel_finish", [p], ctypes.c_int),
        ("ANeuralNetworksCompilation_createForDevices",
         [p, ctypes.POINTER(p), u32, ctypes.POINTER(p)], ctypes.c_int),
        ("ANeuralNetworksCompilation_create",
         [p, ctypes.POINTER(p)], ctypes.c_int),
        ("ANeuralNetworksCompilation_finish", [p], ctypes.c_int),
        ("ANeuralNetworksExecution_create",
         [p, ctypes.POINTER(p)], ctypes.c_int),
        ("ANeuralNetworksExecution_setReusable", [p, ctypes.c_bool], ctypes.c_int),
        ("ANeuralNetworksExecution_setInput",
         [p, u32, ctypes.POINTER(_OperandType), ctypes.c_void_p, ctypes.c_size_t],
         ctypes.c_int),
        ("ANeuralNetworksExecution_setOutput",
         [p, u32, ctypes.POINTER(_OperandType), ctypes.c_void_p, ctypes.c_size_t],
         ctypes.c_int),
        ("ANeuralNetworksExecution_compute", [p], ctypes.c_int),
        ("ANeuralNetworksExecution_free", [p], None),
        ("ANeuralNetworksCompilation_free", [p], None),
        ("ANeuralNetworksModel_free", [p], None),
    ]:
        try:
            f = getattr(lib, name)
        except AttributeError:
            continue
        f.argtypes = args
        f.restype = restype


def _nnapi_vector_add(device_index: int, n: int = 4096,
                       repeats: int = 8) -> dict[str, Any]:
    lib = _nnapi_lib()
    if lib is None:
        return {"ok": False, "error": "NNAPI library unavailable"}
    _bind_nnapi(lib)
    p = ctypes.c_void_p
    u32 = ctypes.c_uint32
    model = p()
    rc = lib.ANeuralNetworksModel_create(ctypes.byref(model))
    if rc != 0:
        return {"ok": False, "error": f"model_create_rc_{rc}"}
    dims = (u32 * 1)(n)
    typ = _OperandType(_TENSOR_FLOAT32, 1, dims, 0.0, 0)
    scalar = _OperandType(1, 0, None, 0.0, 0)
    compilation = p()
    execution = p()
    try:
        for t in (typ, typ, scalar, typ):
            rc = lib.ANeuralNetworksModel_addOperand(model, ctypes.byref(t))
            if rc != 0:
                return {"ok": False, "error": f"add_operand_rc_{rc}"}
        activation = ctypes.c_int32(_FUSED_NONE)
        rc = lib.ANeuralNetworksModel_setOperandValue(
            model, 2, ctypes.byref(activation), ctypes.sizeof(activation))
        if rc != 0:
            return {"ok": False, "error": f"set_activation_rc_{rc}"}
        ins = (u32 * 3)(0, 1, 2)
        outs = (u32 * 1)(3)
        rc = lib.ANeuralNetworksModel_addOperation(model, _ADD, 3, ins, 1, outs)
        if rc != 0:
            return {"ok": False, "error": f"add_operation_rc_{rc}"}
        mi = (u32 * 2)(0, 1)
        mo = (u32 * 1)(3)
        rc = lib.ANeuralNetworksModel_identifyInputsAndOutputs(model, 2, mi, 1, mo)
        if rc != 0:
            return {"ok": False, "error": f"identify_io_rc_{rc}"}
        rc = lib.ANeuralNetworksModel_finish(model)
        if rc != 0:
            return {"ok": False, "error": f"finish_rc_{rc}"}
        target = next((d for d in nnapi_devices()
                       if d.get("index") == device_index), None)
        if not target or not target.get("_ptr"):
            return {"ok": False, "error": "device_not_found"}
        devs = (p * 1)(p(target["_ptr"]))
        rc = lib.ANeuralNetworksCompilation_createForDevices(
            model, devs, 1, ctypes.byref(compilation))
        if rc != 0:
            return {"ok": False, "error": f"compile_rc_{rc}"}
        rc = lib.ANeuralNetworksCompilation_finish(compilation)
        if rc != 0:
            return {"ok": False, "error": f"compile_finish_rc_{rc}"}
        rc = lib.ANeuralNetworksExecution_create(compilation, ctypes.byref(execution))
        if rc != 0:
            return {"ok": False, "error": f"execution_create_rc_{rc}"}
        if hasattr(lib, "ANeuralNetworksExecution_setReusable"):
            rc = lib.ANeuralNetworksExecution_setReusable(execution, True)
            if rc != 0:
                return {"ok": False, "error": f"execution_reusable_rc_{rc}"}
        a = (ctypes.c_float * n)(*[float(i % 101) for i in range(n)])
        b = (ctypes.c_float * n)(*[float((i * 3) % 97) for i in range(n)])
        out = (ctypes.c_float * n)()
        size = ctypes.sizeof(a)
        rc = lib.ANeuralNetworksExecution_setInput(execution, 0, None, a, size)
        if rc != 0:
            return {"ok": False, "error": f"set_input0_rc_{rc}"}
        rc = lib.ANeuralNetworksExecution_setInput(execution, 1, None, b, size)
        if rc != 0:
            return {"ok": False, "error": f"set_input1_rc_{rc}"}
        rc = lib.ANeuralNetworksExecution_setOutput(execution, 0, None, out, size)
        if rc != 0:
            return {"ok": False, "error": f"set_output_rc_{rc}"}
        timings = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            rc = lib.ANeuralNetworksExecution_compute(execution)
            timings.append(time.perf_counter() - t0)
            if rc != 0:
                return {"ok": False, "error": f"compute_rc_{rc}"}
        good = all(abs(float(out[i]) - (float(a[i]) + float(b[i]))) < 1e-4
                   for i in range(0, n, max(1, n // 17)))
        return {"ok": good, "device_index": device_index, "n": n,
                "repeats": repeats, "median_ms": round(
                    sorted(timings)[len(timings) // 2] * 1000.0, 3),
                "min_ms": round(min(timings) * 1000.0, 3),
                "verify": good}
    finally:
        if execution:
            lib.ANeuralNetworksExecution_free(execution)
        if compilation:
            lib.ANeuralNetworksCompilation_free(compilation)
        lib.ANeuralNetworksModel_free(model)
def nnapi_report(run_selftest: bool = False) -> dict[str, Any]:
    devices = nnapi_devices()
    visible = []
    for d in devices:
        x = dict(d)
        x.pop("_ptr", None)
        visible.append(x)
    tests: list[dict[str, Any]] = []
    if run_selftest:
        for d in devices:
            if d.get("accelerator") and d.get("name"):
                tests.append(_nnapi_vector_add(int(d["index"])))
                tests[-1]["device_name"] = d["name"]
    return {"available": bool(devices), "devices": visible, "tests": tests}


def transcription_runtime() -> dict[str, Any]:
    """Report cloud ASR configuration without probing local model files."""
    try:
        from ..transcription.engine import configured_provider_count, PARAKEET_MODEL
        count = configured_provider_count()
        return {"engine": "nvidia-parakeet-ctc-1.1b-asr",
                "model": PARAKEET_MODEL, "providers": count,
                "ok": count > 0, "local_model_required": False}
    except Exception as exc:
        return {"engine": "nvidia-parakeet-ctc-1.1b-asr",
                "providers": 0, "ok": False,
                "local_model_required": False,
                "reason": type(exc).__name__}


def report(run_selftest: bool = False) -> dict[str, Any]:
    v = vulkan()
    o = opencl()
    n = nnapi_report(run_selftest=run_selftest)
    codecs = media_codecs()
    try:
        from . import ffmpeg as ffmpeg_media
        vk_runtime = ffmpeg_media.vulkan_status()
    except Exception as exc:
        vk_runtime = {"available": False, "reason": f"probe error: {exc}"}
    return {
        "system": system(),
        "media_codecs": codecs,
        "vulkan": v,
        "opencl": o,
        "nnapi": n,
        "transcription": transcription_runtime(),
        "project_defaults": {
            "hardware_video_decode": True,
            "hardware_audio_decode": True,
            "hevc_first": False,
            "h264_first": True,
            "vulkan_video_filters": bool(
                (config.load().get("quality") or {}).get(
                    "vulkan_video_filters", False)),
        },
        "vulkan_filter_runtime": vk_runtime,
    }


def production_backend() -> dict[str, str]:
    codecs = media_codecs()
    o = opencl()
    n = nnapi_devices()
    try:
        from . import ffmpeg
        vulkan_ok = ffmpeg.vulkan_available()
    except Exception:
        vulkan_ok = False
    encoders = codecs.get("encoders", [])
    if "h264_mediacodec" in encoders:
        video_encode = "h264_mediacodec"
    else:
        # libx264 is the software AVC recovery path. Keep HEVC available for
        # capability reporting, but do not select it for production rendering.
        video_encode = "libx264"
    return {
        "video_encode": video_encode,
        "video_decode": ("mediacodec"
                         if codecs.get("decoders") else "software"),
        # Never report Vulkan merely because a Vulkan device or filter name
        # exists. This is the result of the complete native filter probe.
        "video_filters": "vulkan" if vulkan_ok else "cpu",
        "opencl": "usable" if o["usable"] else "unavailable",
        "local_ai": "nnapi_accelerator" if any(
            d.get("accelerator") for d in n) else "cpu",
    }
def nnapi_auto_smoke(n: int = 4096, repeats: int = 8) -> dict[str, Any]:
    """Run a tiny graph through NNAPI's normal device selection."""
    lib = _nnapi_lib()
    if lib is None:
        return {"ok": False, "error": "NNAPI library unavailable"}
    _bind_nnapi(lib)
    p = ctypes.c_void_p
    u32 = ctypes.c_uint32
    model = p()
    rc = lib.ANeuralNetworksModel_create(ctypes.byref(model))
    if rc != 0:
        return {"ok": False, "error": f"model_create_rc_{rc}"}
    dims = (u32 * 1)(n)
    typ = _OperandType(_TENSOR_FLOAT32, 1, dims, 0.0, 0)
    scalar = _OperandType(1, 0, None, 0.0, 0)
    comp = p()
    exe = p()
    try:
        for t in (typ, typ, scalar, typ):
            rc = lib.ANeuralNetworksModel_addOperand(model, ctypes.byref(t))
            if rc != 0:
                return {"ok": False, "error": f"add_operand_rc_{rc}"}
        activation = ctypes.c_int32(_FUSED_NONE)
        rc = lib.ANeuralNetworksModel_setOperandValue(
            model, 2, ctypes.byref(activation), ctypes.sizeof(activation))
        if rc != 0:
            return {"ok": False, "error": f"set_activation_rc_{rc}"}
        ins = (u32 * 3)(0, 1, 2)
        outs = (u32 * 1)(3)
        rc = lib.ANeuralNetworksModel_addOperation(model, _ADD, 3, ins, 1, outs)
        if rc != 0:
            return {"ok": False, "error": f"add_operation_rc_{rc}"}
        mi = (u32 * 2)(0, 1)
        mo = (u32 * 1)(3)
        rc = lib.ANeuralNetworksModel_identifyInputsAndOutputs(model, 2, mi, 1, mo)
        if rc != 0:
            return {"ok": False, "error": f"identify_io_rc_{rc}"}
        rc = lib.ANeuralNetworksModel_finish(model)
        if rc != 0:
            return {"ok": False, "error": f"finish_rc_{rc}"}
        rc = lib.ANeuralNetworksCompilation_create(model, ctypes.byref(comp))
        if rc != 0:
            return {"ok": False, "error": f"compile_rc_{rc}"}
        rc = lib.ANeuralNetworksCompilation_finish(comp)
        if rc != 0:
            return {"ok": False, "error": f"compile_finish_rc_{rc}"}
        rc = lib.ANeuralNetworksExecution_create(comp, ctypes.byref(exe))
        if rc != 0:
            return {"ok": False, "error": f"execution_create_rc_{rc}"}
        if hasattr(lib, "ANeuralNetworksExecution_setReusable"):
            rc = lib.ANeuralNetworksExecution_setReusable(exe, True)
            if rc != 0:
                return {"ok": False, "error": f"execution_reusable_rc_{rc}"}
        a = (ctypes.c_float * n)(*[float(i % 101) for i in range(n)])
        b = (ctypes.c_float * n)(*[float((i * 3) % 97) for i in range(n)])
        out = (ctypes.c_float * n)()
        size = ctypes.sizeof(a)
        for slot, value in ((0, a), (1, b)):
            rc = lib.ANeuralNetworksExecution_setInput(exe, slot, None, value, size)
            if rc != 0:
                return {"ok": False, "error": f"set_input{slot}_rc_{rc}"}
        rc = lib.ANeuralNetworksExecution_setOutput(exe, 0, None, out, size)
        if rc != 0:
            return {"ok": False, "error": f"set_output_rc_{rc}"}
        times = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            rc = lib.ANeuralNetworksExecution_compute(exe)
            times.append(time.perf_counter() - t0)
            if rc != 0:
                return {"ok": False, "error": f"compute_rc_{rc}"}
        good = all(abs(float(out[i]) - (float(a[i]) + float(b[i]))) < 1e-4
                   for i in range(0, n, max(1, n // 17)))
        return {"ok": good, "n": n, "repeats": repeats, "verify": good,
                "median_ms": round(sorted(times)[len(times) // 2] * 1000, 3),
                "min_ms": round(min(times) * 1000, 3)}
    finally:
        if exe:
            lib.ANeuralNetworksExecution_free(exe)
        if comp:
            lib.ANeuralNetworksCompilation_free(comp)
        lib.ANeuralNetworksModel_free(model)
