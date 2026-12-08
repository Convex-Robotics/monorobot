"""The OpenH264 2.7.0 encoder through ``ctypes``, with the recording settings.

The structures match the 2.7.0 headers' LP64 layout, the same on macOS arm64 and Linux x86_64; ``check_layout``
keeps their sizes. Forced IDRs are never skipped, so parts cut at whole seconds need no re-encode.
"""

from __future__ import annotations

import ctypes as C
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Sizes in the 2.7.0 headers.
MAX_SLICES_NUM_TMP = 35
MAX_SPATIAL_LAYER_NUM = 4
MAX_LAYER_NUM_OF_FRAME = 128

# Enum values, checked against the 2.7.0 headers.
CAMERA_VIDEO_REAL_TIME = 0
RC_QUALITY_MODE, RC_BITRATE_MODE, RC_BUFFERBASED_MODE, RC_TIMESTAMP_MODE = 0, 1, 2, 3
LOW_COMPLEXITY = 0
CONSTANT_ID = 0
PRO_BASELINE = 66
SM_SINGLE_SLICE = 0
VIDEO_FORMAT_I420 = 23
FT_INVALID, FT_IDR, FT_I, FT_P, FT_SKIP, FT_IPMIXED = 0, 1, 2, 3, 4, 5
ENCODER_OPTION_DATAFORMAT = 0
ENCODER_OPTION_TRACE_LEVEL = 25
ENCODER_OPTION_GET_STATISTICS = 28
WELS_LOG_ERROR = 1
ALL_LAYERS = -1                    # ForceIntraFrame's iLayerId: every layer

VERSION = (2, 7)             # the major and minor version these structures are for


class OpenH264Error(RuntimeError):
    pass


class LoadError(OpenH264Error):
    """The library can't be loaded here, or isn't 2.7.

    ``str()`` is for the log and may name a path; ``public`` is the reason in fixed words, for serve's answers.
    """

    def __init__(self, message: str, public: str = "the codec library doesn't load") -> None:
        super().__init__(message)
        self.public = public


class EncodeError(OpenH264Error):
    """The encoder refused its settings or a picture."""


class SSliceArgument(C.Structure):
    _fields_ = [("uiSliceMode", C.c_int), ("uiSliceNum", C.c_uint),
                ("uiSliceMbNum", C.c_uint * MAX_SLICES_NUM_TMP), ("uiSliceSizeConstraint", C.c_uint)]


class SSpatialLayerConfig(C.Structure):
    _fields_ = [("iVideoWidth", C.c_int), ("iVideoHeight", C.c_int), ("fFrameRate", C.c_float),
                ("iSpatialBitrate", C.c_int), ("iMaxSpatialBitrate", C.c_int), ("uiProfileIdc", C.c_int),
                ("uiLevelIdc", C.c_int), ("iDLayerQp", C.c_int), ("sSliceArgument", SSliceArgument),
                ("bVideoSignalTypePresent", C.c_bool), ("uiVideoFormat", C.c_ubyte), ("bFullRange", C.c_bool),
                ("bColorDescriptionPresent", C.c_bool), ("uiColorPrimaries", C.c_ubyte),
                ("uiTransferCharacteristics", C.c_ubyte), ("uiColorMatrix", C.c_ubyte),
                ("bAspectRatioPresent", C.c_bool), ("eAspectRatio", C.c_int),
                ("sAspectRatioExtWidth", C.c_ushort), ("sAspectRatioExtHeight", C.c_ushort)]


class SEncParamExt(C.Structure):
    _fields_ = [("iUsageType", C.c_int), ("iPicWidth", C.c_int), ("iPicHeight", C.c_int),
                ("iTargetBitrate", C.c_int), ("iRCMode", C.c_int), ("fMaxFrameRate", C.c_float),
                ("iTemporalLayerNum", C.c_int), ("iSpatialLayerNum", C.c_int),
                ("sSpatialLayers", SSpatialLayerConfig * MAX_SPATIAL_LAYER_NUM),
                ("iComplexityMode", C.c_int), ("uiIntraPeriod", C.c_uint), ("iNumRefFrame", C.c_int),
                ("eSpsPpsIdStrategy", C.c_int), ("bPrefixNalAddingCtrl", C.c_bool), ("bEnableSSEI", C.c_bool),
                ("bSimulcastAVC", C.c_bool), ("iPaddingFlag", C.c_int), ("iEntropyCodingModeFlag", C.c_int),
                ("bEnableFrameSkip", C.c_bool), ("iMaxBitrate", C.c_int), ("iMaxQp", C.c_int), ("iMinQp", C.c_int),
                ("uiMaxNalSize", C.c_uint), ("bEnableLongTermReference", C.c_bool), ("iLTRRefNum", C.c_int),
                ("iLtrMarkPeriod", C.c_uint), ("iMultipleThreadIdc", C.c_ushort), ("bUseLoadBalancing", C.c_bool),
                ("iLoopFilterDisableIdc", C.c_int), ("iLoopFilterAlphaC0Offset", C.c_int),
                ("iLoopFilterBetaOffset", C.c_int), ("bEnableDenoise", C.c_bool),
                ("bEnableBackgroundDetection", C.c_bool), ("bEnableAdaptiveQuant", C.c_bool),
                ("bEnableFrameCroppingFlag", C.c_bool), ("bEnableSceneChangeDetect", C.c_bool),
                ("bIsLosslessLink", C.c_bool), ("bFixRCOverShoot", C.c_bool), ("iIdrBitrateRatio", C.c_int),
                ("bPsnrY", C.c_bool), ("bPsnrU", C.c_bool), ("bPsnrV", C.c_bool)]


class SSourcePicture(C.Structure):
    _fields_ = [("iColorFormat", C.c_int), ("iStride", C.c_int * 4), ("pData", C.POINTER(C.c_ubyte) * 4),
                ("iPicWidth", C.c_int), ("iPicHeight", C.c_int), ("uiTimeStamp", C.c_longlong),
                ("bPsnrY", C.c_bool), ("bPsnrU", C.c_bool), ("bPsnrV", C.c_bool)]


class SLayerBSInfo(C.Structure):
    _fields_ = [("uiTemporalId", C.c_ubyte), ("uiSpatialId", C.c_ubyte), ("uiQualityId", C.c_ubyte),
                ("eFrameType", C.c_int), ("uiLayerType", C.c_ubyte), ("iSubSeqId", C.c_int), ("iNalCount", C.c_int),
                ("pNalLengthInByte", C.POINTER(C.c_int)), ("pBsBuf", C.POINTER(C.c_ubyte)), ("rPsnr", C.c_float * 3)]


class SFrameBSInfo(C.Structure):
    _fields_ = [("iLayerNum", C.c_int), ("sLayerInfo", SLayerBSInfo * MAX_LAYER_NUM_OF_FRAME),
                ("eFrameType", C.c_int), ("iFrameSizeInBytes", C.c_int), ("uiTimeStamp", C.c_longlong)]


class OpenH264Version(C.Structure):
    _fields_ = [("uMajor", C.c_uint), ("uMinor", C.c_uint), ("uRevision", C.c_uint), ("uReserved", C.c_uint)]


# sizeof in the 2.7.0 headers (LP64).
EXPECTED_SIZES: dict[type, int] = {
    SEncParamExt: 924, SSpatialLayerConfig: 200, SSliceArgument: 152, SSourcePicture: 80,
    SFrameBSInfo: 7192, SLayerBSInfo: 56,
}

# The C interface: ``ISVCEncoder`` is ``const ISVCEncoderVtbl*``, and each method takes an ``ISVCEncoder*``.
_P = C.c_void_p
_VTABLE = (
    ("Initialize", C.c_int, (_P, _P)),
    ("InitializeExt", C.c_int, (_P, C.POINTER(SEncParamExt))),
    ("GetDefaultParams", C.c_int, (_P, C.POINTER(SEncParamExt))),
    ("Uninitialize", C.c_int, (_P,)),
    ("EncodeFrame", C.c_int, (_P, C.POINTER(SSourcePicture), C.POINTER(SFrameBSInfo))),
    ("EncodeParameterSets", C.c_int, (_P, C.POINTER(SFrameBSInfo))),
    # The C header declares ForceIntraFrame(ISVCEncoder*, bool), but the C++ method behind the vtable also takes
    # int iLayerId: called through the C type, iLayerId would be whatever the third argument register held.
    ("ForceIntraFrame", C.c_int, (_P, C.c_bool, C.c_int)),
    ("SetOption", C.c_int, (_P, C.c_int, _P)),
    ("GetOption", C.c_int, (_P, C.c_int, _P)),
)


class _Vtable(C.Structure):
    _fields_ = [(name, C.CFUNCTYPE(result, *args)) for name, result, args in _VTABLE]


def check_layout() -> None:
    """``LoadError`` when a structure here differs in size from the 2.7.0 headers (a platform that isn't LP64)."""
    bad = {kind.__name__: (C.sizeof(kind), size) for kind, size in EXPECTED_SIZES.items() if C.sizeof(kind) != size}
    if bad:
        raise LoadError(f"the encoder's structures don't have the 2.7.0 headers' sizes here: {bad}",
                        "the codec's structures don't fit this computer")


@dataclass(frozen=True)
class Settings:
    """The encoder settings of every recording and encoded clip."""

    bitrate: int = 1_000_000          # target, bits a second
    max_bitrate: int = 1_000_000      # maximum, bits a second
    # Bitrate mode settles at 1.77 Mbit/s on noise, and buffer mode fails at these settings.
    rc_mode: int = RC_TIMESTAMP_MODE
    frame_skip: bool = True
    # Without a QP floor the encoder spends the whole budget even on an easy scene.
    min_qp: int = 26
    max_qp: int = 51
    threads: int = 1


RECORDING = Settings()


class Library:
    """The loaded library: ``version`` is what it says, ``"2.7.0.2610"`` for the pinned one."""

    def __init__(self, path: Path, cdll: Any) -> None:
        self.path = path
        self._cdll = cdll
        self.version = self._version()

    def _version(self) -> str:
        found = OpenH264Version()
        self._cdll.WelsGetCodecVersionEx(C.byref(found))
        return f"{found.uMajor}.{found.uMinor}.{found.uRevision}.{found.uReserved}"

    def create(self) -> C.c_void_p:
        handle = C.c_void_p()
        status = self._cdll.WelsCreateSVCEncoder(C.byref(handle))
        if status != 0 or not handle:
            raise EncodeError(f"WelsCreateSVCEncoder answered {status}")
        return handle

    def destroy(self, handle: C.c_void_p) -> None:
        self._cdll.WelsDestroySVCEncoder(handle)


def load(path: Path | str) -> Library:
    """The library at absolute ``path``. ``LoadError`` for a relative path, or one that doesn't load or isn't 2.7."""
    path = Path(path)
    if not path.is_absolute():
        raise LoadError("the codec library is loaded by absolute path only",
                        "the codec library is loaded by absolute path only")
    check_layout()
    try:
        cdll = C.CDLL(os.fspath(path))
        cdll.WelsCreateSVCEncoder.argtypes = [C.POINTER(C.c_void_p)]
        cdll.WelsCreateSVCEncoder.restype = C.c_int
        cdll.WelsDestroySVCEncoder.argtypes = [C.c_void_p]
        cdll.WelsDestroySVCEncoder.restype = None
        cdll.WelsGetCodecVersionEx.argtypes = [C.POINTER(OpenH264Version)]
        cdll.WelsGetCodecVersionEx.restype = None
    except (OSError, AttributeError) as exc:
        raise LoadError(f"the codec library doesn't load: {exc}",
                        "the codec library doesn't load (dlopen failed)") from exc
    library = Library(path, cdll)
    major, minor = (int(part) for part in library.version.split(".")[:2])
    if (major, minor) != VERSION:
        raise LoadError(f"the codec library is {library.version}, not {VERSION[0]}.{VERSION[1]}",
                        f"the codec library is {library.version}, not {VERSION[0]}.{VERSION[1]}")
    return library


class Encoder:
    """One H.264 encoder of ``width`` x ``height`` pictures (even numbers) at about ``fps`` pictures a second."""

    def __init__(self, library: Library, width: int, height: int, fps: float, settings: Settings = RECORDING) -> None:
        if width < 16 or height < 16 or width % 2 or height % 2:
            raise EncodeError(f"a picture of {width}x{height} can't be encoded: both sides even, at least 16")
        self.library = library
        self.width, self.height = width, height
        self._handle = library.create()
        self._vtable = C.cast(self._handle, C.POINTER(C.POINTER(_Vtable))).contents.contents
        try:
            self._setup(fps, settings)
        except BaseException:
            self.close()
            raise
        picture = SSourcePicture()
        picture.iColorFormat = VIDEO_FORMAT_I420
        picture.iPicWidth, picture.iPicHeight = width, height
        picture.iStride[0], picture.iStride[1], picture.iStride[2] = width, width // 2, width // 2
        self._picture = picture
        self._out = SFrameBSInfo()

    @property
    def version(self) -> str:
        return self.library.version

    def _option(self, option: int, value: int) -> None:
        number = C.c_int(value)
        self._vtable.SetOption(self._handle, option, C.cast(C.byref(number), C.c_void_p))

    def _setup(self, fps: float, settings: Settings) -> None:
        self._option(ENCODER_OPTION_TRACE_LEVEL, WELS_LOG_ERROR)
        params = SEncParamExt()
        status = self._vtable.GetDefaultParams(self._handle, C.byref(params))
        if status != 0:
            raise EncodeError(f"GetDefaultParams answered {status}")
        params.iUsageType = CAMERA_VIDEO_REAL_TIME
        params.iPicWidth, params.iPicHeight = self.width, self.height
        params.iTargetBitrate, params.iMaxBitrate = settings.bitrate, settings.max_bitrate
        params.iRCMode = settings.rc_mode
        params.fMaxFrameRate = float(fps)
        params.iTemporalLayerNum = 1
        params.iSpatialLayerNum = 1
        params.iComplexityMode = LOW_COMPLEXITY
        params.uiIntraPeriod = 0                        # IDRs only when asked: each whole second
        params.iNumRefFrame = 1
        # The default strategy changes the PPS id at every IDR, which one avcC cannot describe.
        params.eSpsPpsIdStrategy = CONSTANT_ID
        params.bPrefixNalAddingCtrl = False
        params.bEnableSSEI = False
        params.iEntropyCodingModeFlag = 0               # CAVLC: Constrained Baseline
        params.bEnableFrameSkip = settings.frame_skip
        params.iMaxQp, params.iMinQp = settings.max_qp, settings.min_qp
        params.iMultipleThreadIdc = settings.threads
        params.bEnableDenoise = False
        layer = params.sSpatialLayers[0]
        layer.iVideoWidth, layer.iVideoHeight = self.width, self.height
        layer.fFrameRate = float(fps)
        layer.iSpatialBitrate, layer.iMaxSpatialBitrate = settings.bitrate, settings.max_bitrate
        layer.uiProfileIdc = PRO_BASELINE
        layer.sSliceArgument.uiSliceMode = SM_SINGLE_SLICE
        status = self._vtable.InitializeExt(self._handle, C.byref(params))
        if status != 0:
            raise EncodeError(f"InitializeExt answered {status}")
        self._option(ENCODER_OPTION_DATAFORMAT, VIDEO_FORMAT_I420)

    def force_idr(self) -> None:
        """Make the next picture an IDR, on every layer."""
        self._vtable.ForceIntraFrame(self._handle, True, ALL_LAYERS)

    def encode(self, i420: Any, ts_ms: int) -> tuple[int, list[bytes]]:
        """``(frame type, NAL units without start codes)`` for one C-contiguous uint8 I420 picture; none if skipped."""
        if not self._handle:
            raise EncodeError("the encoder is closed")
        width, height = self.width, self.height
        size = width * height
        if getattr(i420, "nbytes", None) != size * 3 // 2 or not i420.flags["C_CONTIGUOUS"] or i420.dtype.itemsize != 1:
            raise EncodeError(f"a picture for a {width}x{height} encoder must be {size * 3 // 2} contiguous bytes")
        base = i420.ctypes.data
        byte = C.POINTER(C.c_ubyte)
        picture = self._picture
        picture.pData[0] = C.cast(base, byte)
        picture.pData[1] = C.cast(base + size, byte)
        picture.pData[2] = C.cast(base + size + size // 4, byte)
        picture.uiTimeStamp = int(ts_ms)
        status = self._vtable.EncodeFrame(self._handle, C.byref(picture), C.byref(self._out))
        if status != 0:
            raise EncodeError(f"EncodeFrame answered {status}")
        frame_type = self._out.eFrameType
        if frame_type in (FT_SKIP, FT_INVALID):
            return frame_type, []
        nals: list[bytes] = []
        for index in range(self._out.iLayerNum):
            layer = self._out.sLayerInfo[index]
            lengths = [layer.pNalLengthInByte[n] for n in range(layer.iNalCount)]
            data = C.string_at(layer.pBsBuf, sum(lengths))
            offset = 0
            for length in lengths:
                nals.append(strip_start_code(data[offset:offset + length]))
                offset += length
        return frame_type, nals

    def close(self) -> None:
        handle, self._handle = self._handle, C.c_void_p()
        if handle:
            self._vtable.Uninitialize(handle)
            self.library.destroy(handle)

    def __enter__(self) -> Encoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def strip_start_code(nal: bytes) -> bytes:
    """A NAL unit without its Annex B start code (``00 00 00 01`` or ``00 00 01``)."""
    if nal.startswith(b"\x00\x00\x00\x01"):
        return nal[4:]
    if nal.startswith(b"\x00\x00\x01"):
        return nal[3:]
    return nal


__all__ = [
    "FT_I",
    "FT_IDR",
    "FT_INVALID",
    "FT_IPMIXED",
    "FT_P",
    "FT_SKIP",
    "RC_TIMESTAMP_MODE",
    "RECORDING",
    "VERSION",
    "EncodeError",
    "Encoder",
    "Library",
    "LoadError",
    "OpenH264Error",
    "Settings",
    "check_layout",
    "load",
    "strip_start_code",
]
