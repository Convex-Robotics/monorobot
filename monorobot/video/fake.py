"""A gray H.264 stream made with no codec at all, for ``MONOROBOT_FAKE_ENCODER=1``.

An IDR is all ``I_16x16`` DC-predicted macroblocks with no residual (DC prediction with no neighbour is 128,
so the picture is mid gray); a P picture skips every macroblock. The SPS crops to the exact size.
"""

from __future__ import annotations

from typing import Any

from monorobot.video.openh264 import FT_IDR, FT_P, EncodeError

VERSION = "fake"
PROFILE_BASELINE = 66
CONSTRAINED_BASELINE_FLAGS = 0xC0          # constraint_set0 and constraint_set1: Constrained Baseline
LOG2_MAX_FRAME_NUM = 8                     # frame_num counts to 255, then an IDR starts it again
# (level_idc, MaxFS in macroblocks, MaxMBPS in macroblocks a second): Table A-1.
LEVELS = (
    (10, 99, 1485), (11, 396, 3000), (12, 396, 6000), (13, 396, 11880), (20, 396, 11880), (21, 792, 19800),
    (22, 1620, 20250), (30, 1620, 40500), (31, 3600, 108000), (32, 5120, 216000), (40, 8192, 245760),
    (42, 8704, 522240), (50, 22080, 589824), (51, 36864, 983040), (52, 36864, 2073600),
)
NAL_SPS, NAL_PPS, NAL_IDR, NAL_SLICE = 7, 8, 5, 1


class BitWriter:
    """Bits, most significant first, with H.264's Exp-Golomb codes and RBSP trailing bits."""

    def __init__(self) -> None:
        self._bits: list[int] = []

    def u(self, bits: int, value: int) -> None:
        for shift in range(bits - 1, -1, -1):
            self._bits.append((value >> shift) & 1)

    def ue(self, value: int) -> None:
        code = value + 1
        length = code.bit_length()
        self.u(length - 1, 0)
        self.u(length, code)

    def se(self, value: int) -> None:
        self.ue(2 * value - 1 if value > 0 else -2 * value)

    def trailing(self) -> None:
        self._bits.append(1)
        while len(self._bits) % 8:
            self._bits.append(0)

    def bytes(self) -> bytes:
        bits = self._bits + [0] * (-len(self._bits) % 8)
        return bytes(
            sum(bit << (7 - n) for n, bit in enumerate(bits[i:i + 8])) for i in range(0, len(bits), 8)
        )


def escape(rbsp: bytes) -> bytes:
    """Emulation prevention: a ``03`` after any two zero bytes that a byte of 0 to 3 follows."""
    out = bytearray()
    zeros = 0
    for byte in rbsp:
        if zeros >= 2 and byte <= 3:
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def nal(ref_idc: int, kind: int, rbsp: bytes) -> bytes:
    return bytes([(ref_idc << 5) | kind]) + escape(rbsp)


def level_for(mbs: int, fps: float) -> int:
    """The smallest level whose frame size and macroblock rate fit ``mbs`` macroblocks at ``fps`` (at least 30)."""
    rate = mbs * max(fps, 30.0)
    for idc, max_fs, max_mbps in LEVELS:
        if mbs <= max_fs and rate <= max_mbps:
            return idc
    return LEVELS[-1][0]


class FakeEncoder:
    """``openh264.Encoder``'s calls, writing a gray picture of ``width`` x ``height`` whatever it is given."""

    version = VERSION

    def __init__(self, width: int, height: int, fps: float = 10.0) -> None:
        if width < 16 or height < 16 or width % 2 or height % 2:
            raise EncodeError(f"a picture of {width}x{height} can't be encoded: both sides even, at least 16")
        self.width, self.height = width, height
        self.mb_width = (width + 15) // 16
        self.mb_height = (height + 15) // 16
        self.mbs = self.mb_width * self.mb_height
        self.level = level_for(self.mbs, fps)
        self.sps = self._sps()
        self.pps = self._pps()
        self._idr = self._idr_slice()
        self._idr_wanted = True
        self._idr_count = 0
        self._frame_num = 0
        self._closed = False

    def _sps(self) -> bytes:
        w = BitWriter()
        w.u(8, PROFILE_BASELINE)
        w.u(8, CONSTRAINED_BASELINE_FLAGS)
        w.u(8, self.level)
        w.ue(0)                                   # seq_parameter_set_id
        w.ue(LOG2_MAX_FRAME_NUM - 4)
        w.ue(2)                                   # pic_order_cnt_type 2: output order is decoding order
        w.ue(1)                                   # max_num_ref_frames
        w.u(1, 0)                                 # gaps_in_frame_num_value_allowed_flag
        w.ue(self.mb_width - 1)
        w.ue(self.mb_height - 1)
        w.u(1, 1)                                 # frame_mbs_only_flag
        w.u(1, 1)                                 # direct_8x8_inference_flag
        right = (self.mb_width * 16 - self.width) // 2       # crop units of 2 samples (4:2:0, frames)
        bottom = (self.mb_height * 16 - self.height) // 2
        if right or bottom:
            w.u(1, 1)                             # frame_cropping_flag
            w.ue(0)
            w.ue(right)
            w.ue(0)
            w.ue(bottom)
        else:
            w.u(1, 0)
        w.u(1, 0)                                 # vui_parameters_present_flag
        w.trailing()
        return nal(3, NAL_SPS, w.bytes())

    @staticmethod
    def _pps() -> bytes:
        w = BitWriter()
        w.ue(0)                                   # pic_parameter_set_id
        w.ue(0)                                   # seq_parameter_set_id
        w.u(1, 0)                                 # entropy_coding_mode_flag: CAVLC
        w.u(1, 0)                                 # bottom_field_pic_order_in_frame_present_flag
        w.ue(0)                                   # num_slice_groups_minus1
        w.ue(0)                                   # num_ref_idx_l0_default_active_minus1
        w.ue(0)                                   # num_ref_idx_l1_default_active_minus1
        w.u(1, 0)                                 # weighted_pred_flag
        w.u(2, 0)                                 # weighted_bipred_idc
        w.se(0)                                   # pic_init_qp_minus26
        w.se(0)                                   # pic_init_qs_minus26
        w.se(0)                                   # chroma_qp_index_offset
        w.u(1, 0)                                 # deblocking_filter_control_present_flag
        w.u(1, 0)                                 # constrained_intra_pred_flag
        w.u(1, 0)                                 # redundant_pic_cnt_present_flag
        w.trailing()
        return nal(3, NAL_PPS, w.bytes())

    def _idr_header(self, idr_pic_id: int) -> BitWriter:
        w = BitWriter()
        w.ue(0)                                   # first_mb_in_slice
        w.ue(7)                                   # slice_type: I, every slice of the picture
        w.ue(0)                                   # pic_parameter_set_id
        w.u(LOG2_MAX_FRAME_NUM, 0)                # frame_num
        w.ue(idr_pic_id)
        w.u(1, 0)                                 # no_output_of_prior_pics_flag
        w.u(1, 0)                                 # long_term_reference_flag
        w.se(0)                                   # slice_qp_delta
        return w

    def _idr_slice(self) -> tuple[bytes, bytes]:
        """The IDR slice, twice: with ``idr_pic_id`` 0 and 1 (two IDRs in a row must differ)."""
        slices = []
        for idr_pic_id in (0, 1):
            w = self._idr_header(idr_pic_id)
            for _ in range(self.mbs):
                w.ue(3)                           # mb_type I_16x16_2_0_0: DC prediction, no coded block
                w.ue(0)                           # intra_chroma_pred_mode: DC
                w.se(0)                           # mb_qp_delta
                w.u(1, 1)                         # coeff_token of the luma DC block: no coefficient (nC 0)
            w.trailing()
            slices.append(nal(3, NAL_IDR, w.bytes()))
        return slices[0], slices[1]

    def _p_slice(self, frame_num: int) -> bytes:
        w = BitWriter()
        w.ue(0)                                   # first_mb_in_slice
        w.ue(5)                                   # slice_type: P, every slice of the picture
        w.ue(0)                                   # pic_parameter_set_id
        w.u(LOG2_MAX_FRAME_NUM, frame_num)
        w.u(1, 0)                                 # num_ref_idx_active_override_flag
        w.u(1, 0)                                 # ref_pic_list_modification_flag_l0
        w.u(1, 0)                                 # adaptive_ref_pic_marking_mode_flag
        w.se(0)                                   # slice_qp_delta
        w.ue(self.mbs)                            # mb_skip_run: every macroblock is skipped
        w.trailing()
        return nal(2, NAL_SLICE, w.bytes())

    def force_idr(self) -> None:
        self._idr_wanted = True

    def encode(self, _i420: Any, _ts_ms: int) -> tuple[int, list[bytes]]:
        """``(FT_IDR, [SPS, PPS, slice])`` or ``(FT_P, [slice])``; the picture itself is not looked at."""
        if self._closed:
            raise EncodeError("the encoder is closed")
        if self._idr_wanted or self._frame_num + 1 >= 1 << LOG2_MAX_FRAME_NUM:
            self._idr_wanted = False
            self._frame_num = 0
            idr = self._idr[self._idr_count % 2]
            self._idr_count += 1
            return FT_IDR, [self.sps, self.pps, idr]
        self._frame_num += 1
        return FT_P, [self._p_slice(self._frame_num)]

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> FakeEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["VERSION", "BitWriter", "FakeEncoder", "escape", "level_for"]
