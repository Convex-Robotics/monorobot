from __future__ import annotations

import ctypes
import functools
import sys

LIBPROC = "/usr/lib/libproc.dylib"
LIBC = "/usr/lib/libSystem.B.dylib"

PROC_ALL_PIDS = 1               # proc_listpids: every process
PROC_PIDLISTFDS = 1             # proc_pidinfo: the open files, as proc_fdinfo
PROX_FDTYPE_VNODE = 1           # a file, a device or a folder (not a socket, a pipe or a kqueue)
PROC_PIDFDVNODEPATHINFO = 2     # proc_pidfdinfo: a vnode's stat and path, as vnode_fdinfowithpath
MAXPATHLEN = 1024
CTL_KERN = 1
KERN_ARGMAX = 8
KERN_PROCARGS2 = 49
NAME_MAX_BYTES = 64             # proc_name gives at most 2 * MAXCOMLEN (32) bytes


class Unavailable(Exception):
    """libproc can't be asked: not macOS, or the library or a symbol is missing."""


class _FdInfo(ctypes.Structure):
    """``struct proc_fdinfo``."""

    _fields_ = [("proc_fd", ctypes.c_int32), ("proc_fdtype", ctypes.c_uint32)]


class _VinfoStat(ctypes.Structure):
    """``struct vinfo_stat``."""

    _fields_ = [
        ("vst_dev", ctypes.c_uint32), ("vst_mode", ctypes.c_uint16), ("vst_nlink", ctypes.c_uint16),
        ("vst_ino", ctypes.c_uint64), ("vst_uid", ctypes.c_uint32), ("vst_gid", ctypes.c_uint32),
        ("vst_atime", ctypes.c_int64), ("vst_atimensec", ctypes.c_int64),
        ("vst_mtime", ctypes.c_int64), ("vst_mtimensec", ctypes.c_int64),
        ("vst_ctime", ctypes.c_int64), ("vst_ctimensec", ctypes.c_int64),
        ("vst_birthtime", ctypes.c_int64), ("vst_birthtimensec", ctypes.c_int64),
        ("vst_size", ctypes.c_int64), ("vst_blocks", ctypes.c_int64), ("vst_blksize", ctypes.c_int32),
        ("vst_flags", ctypes.c_uint32), ("vst_gen", ctypes.c_uint32), ("vst_rdev", ctypes.c_uint32),
        ("vst_qspare", ctypes.c_int64 * 2),
    ]


class _VnodeInfoPath(ctypes.Structure):
    """``struct vnode_info_path``: ``struct vnode_info`` (the stat, the type, the file system's id), then the path."""

    _fields_ = [
        ("vi_stat", _VinfoStat), ("vi_type", ctypes.c_int), ("vi_pad", ctypes.c_int),
        ("vi_fsid", ctypes.c_int32 * 2), ("vip_path", ctypes.c_char * MAXPATHLEN),
    ]


class _ProcFileInfo(ctypes.Structure):
    """``struct proc_fileinfo``."""

    _fields_ = [
        ("fi_openflags", ctypes.c_uint32), ("fi_status", ctypes.c_uint32), ("fi_offset", ctypes.c_int64),
        ("fi_type", ctypes.c_int32), ("fi_guardflags", ctypes.c_uint32),
    ]


class _VnodeFdInfoWithPath(ctypes.Structure):
    """``struct vnode_fdinfowithpath``: what ``PROC_PIDFDVNODEPATHINFO`` answers (1200 bytes)."""

    _fields_ = [("pfi", _ProcFileInfo), ("pvip", _VnodeInfoPath)]


@functools.cache
def _libs() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    if sys.platform != "darwin":
        raise Unavailable("libproc is only on macOS")
    try:
        proc = ctypes.CDLL(LIBPROC, use_errno=True)
        libc = ctypes.CDLL(LIBC, use_errno=True)
        int_, u32, ptr = ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p
        for lib, name, argtypes in (
            (proc, "proc_listpids", [u32, u32, ptr, int_]),
            (proc, "proc_pidinfo", [int_, int_, ctypes.c_uint64, ptr, int_]),
            (proc, "proc_pidfdinfo", [int_, int_, int_, ptr, int_]),
            (proc, "proc_name", [int_, ptr, u32]),
            (libc, "sysctl", [ctypes.POINTER(int_), ctypes.c_uint, ptr, ctypes.POINTER(ctypes.c_size_t), ptr,
                              ctypes.c_size_t]),
        ):
            function = getattr(lib, name)
            function.restype, function.argtypes = int_, argtypes
    except (OSError, AttributeError) as exc:
        raise Unavailable(f"could not load libproc ({exc})") from exc
    return proc, libc


def pids() -> list[int]:
    proc, _ = _libs()
    size = proc.proc_listpids(PROC_ALL_PIDS, 0, None, 0)
    while size > 0:
        found = (ctypes.c_int * (size // ctypes.sizeof(ctypes.c_int) + 64))()
        got = proc.proc_listpids(PROC_ALL_PIDS, 0, found, ctypes.sizeof(found))
        if got <= 0:
            break
        if got < ctypes.sizeof(found):
            return [pid for pid in found[: got // ctypes.sizeof(ctypes.c_int)] if pid > 0]
        size = got * 2
    return []


def open_paths(pid: int) -> list[str] | None:
    proc, _ = _libs()
    size = proc.proc_pidinfo(pid, PROC_PIDLISTFDS, 0, None, 0)
    if size <= 0:
        return None
    fds = (_FdInfo * (size // ctypes.sizeof(_FdInfo)))()
    got = proc.proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, ctypes.sizeof(fds))
    if got <= 0:
        return None
    info = _VnodeFdInfoWithPath()
    paths: list[str] = []
    for fd in fds[: got // ctypes.sizeof(_FdInfo)]:
        if fd.proc_fdtype != PROX_FDTYPE_VNODE:
            continue
        if proc.proc_pidfdinfo(pid, fd.proc_fd, PROC_PIDFDVNODEPATHINFO, ctypes.byref(info),
                               ctypes.sizeof(info)) != ctypes.sizeof(info):
            continue                            # closed meanwhile
        path = info.pvip.vip_path.decode("utf-8", "surrogateescape")
        if path:
            paths.append(path)
    return paths


def command_line(pid: int) -> list[str]:
    _, libc = _libs()
    argmax = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(argmax))
    mib = (ctypes.c_int * 2)(CTL_KERN, KERN_ARGMAX)
    if libc.sysctl(mib, 2, ctypes.byref(argmax), ctypes.byref(size), None, 0) != 0 or argmax.value <= 0:
        return []
    buffer = ctypes.create_string_buffer(argmax.value)
    size = ctypes.c_size_t(argmax.value)
    mib = (ctypes.c_int * 3)(CTL_KERN, KERN_PROCARGS2, pid)
    if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
        return []
    return _parse_procargs(buffer.raw[: size.value])


def _parse_procargs(raw: bytes) -> list[str]:
    """``KERN_PROCARGS2``'s answer: ``argc`` (an int), the executable's path, NUL padding, then ``argc`` strings."""
    if len(raw) < 4:
        return []
    argc = int.from_bytes(raw[:4], sys.byteorder)
    rest = raw[4:]
    end = rest.find(b"\0")
    if end < 0:
        return []
    at = end
    while at < len(rest) and rest[at] == 0:
        at += 1
    args = rest[at:].split(b"\0")[:argc]
    return [arg.decode("utf-8", "surrogateescape") for arg in args]


def name(pid: int) -> str:
    proc, _ = _libs()
    buffer = ctypes.create_string_buffer(NAME_MAX_BYTES)
    if proc.proc_name(pid, buffer, NAME_MAX_BYTES) <= 0:
        return ""
    return buffer.value.decode("utf-8", "replace")


__all__ = ["Unavailable", "command_line", "name", "open_paths", "pids"]
