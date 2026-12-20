#!/usr/bin/env python3
"""Zero-copy GGUF v3 reader/writer and bit-exact AI-Rig quantizer/dequantizer for Colab H100."""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# GGUF QuantType IDs matching `crates/airig-gguf/src/quant.rs`
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_MXFP8 = 43

# `(block_elems, block_bytes)`
QUANT_GEOM: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_MXFP4: (32, 17),
    GGML_TYPE_MXFP8: (32, 33),
}

# Exact `KVALUES_MXFP4` from `crates/airig-gguf/src/tables.rs`
KVALUES_MXFP4_NP = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def _build_e8m0_half_lut() -> np.ndarray:
    u = np.zeros(256, dtype=np.uint32)
    u[0] = 0x0020_0000
    u[1] = 0x0040_0000
    idx = np.arange(2, 256, dtype=np.uint32)
    u[2:] = (idx - 1) << np.uint32(23)
    return u.view(np.float32)


E8M0_HALF_LUT_NP = _build_e8m0_half_lut()


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 0:
            lut[b] = s * (m / 512.0)
        elif e == 15 and m == 7:
            lut[b] = np.nan
        else:
            lut[b] = s * np.ldexp(1.0 + m * 0.125, e - 7)
    return lut


FP8_E4M3_LUT_NP = _build_fp8_e4m3_lut()


@dataclass
class GgufMetaEntry:
    key: str
    vtype: int
    value: Any
    elem_type: int | None = None


@dataclass
class GgufTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF order: (ne0, ne1, ...) where ne0 is innermost contiguous dim
    qtype: int
    rel_offset: int
    abs_offset: int
    n_bytes: int


class GgufReader:
    """Memory-mapped GGUF v3 reader preserving raw metadata types for lossless re-export."""

    _SCALAR_FMTS: dict[int, str] = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        pos = 0

        if self._mm[pos : pos + 4] != b"GGUF":
            raise ValueError(f"{self.path}: invalid GGUF magic")
        pos += 4
        self.version, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mm, pos)
        pos += 20

        self.meta_list: list[GgufMetaEntry] = []
        self.meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype = struct.unpack_from("<I", self._mm, pos)[0]
            pos += 4
            val, elem_t, pos = self._read_val(vtype, pos)
            self.meta_list.append(GgufMetaEntry(key, vtype, val, elem_t))
            self.meta[key] = val

        self.alignment = int(self.meta.get("general.alignment", 32))
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            nd = struct.unpack_from("<I", self._mm, pos)[0]
            pos += 4
            dims = struct.unpack_from(f"<{nd}Q", self._mm, pos)
            pos += 8 * nd
            qtype, rel_off = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            raw_tensors.append((name, dims, qtype, rel_off))

        self.data_start = ((pos + self.alignment - 1) // self.alignment) * self.alignment
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.tensor_order: list[str] = []
        for name, dims, qtype, rel_off in raw_tensors:
            n_elems = 1
            for d in dims:
                n_elems *= d
            bs, bb = QUANT_GEOM[qtype]
            n_bytes = (n_elems // bs) * bb
            info = GgufTensorInfo(
                name=name,
                dims=dims,
                qtype=qtype,
                rel_offset=rel_off,
                abs_offset=self.data_start + rel_off,
                n_bytes=n_bytes,
            )
            self.tensors[name] = info
            self.tensor_order.append(name)

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def __enter__(self) -> GgufReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _read_str(self, pos: int) -> tuple[str, int]:
        slen = struct.unpack_from("<Q", self._mm, pos)[0]
        pos += 8
        s = bytes(self._mm[pos : pos + slen]).decode("utf-8", errors="replace")
        return s, pos + slen

    def _read_val(self, vtype: int, pos: int) -> tuple[Any, int | None, int]:
        if vtype in self._SCALAR_FMTS:
            fmt = self._SCALAR_FMTS[vtype]
            sz = struct.calcsize(fmt)
            val = struct.unpack_from(fmt, self._mm, pos)[0]
            return val, None, pos + sz
        if vtype == 8:
            s, pos = self._read_str(pos)
            return s, None, pos
        if vtype == 9:
            elem_t, alen = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            if elem_t in self._SCALAR_FMTS:
                fmt = self._SCALAR_FMTS[elem_t]
                sz = struct.calcsize(fmt)
                raw = bytes(self._mm[pos : pos + alen * sz])
                arr = list(struct.unpack(f"<{alen}{fmt[1:]}", raw)) if alen <= 65536 else raw
                return arr, elem_t, pos + alen * sz
            items = []
            for _ in range(alen):
                v, _, pos = self._read_val(elem_t, pos)
                items.append(v)
            return items, elem_t, pos
        raise ValueError(f"Unsupported GGUF metadata vtype={vtype}")

    def raw_tensor_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        return memoryview(self._mm)[info.abs_offset : info.abs_offset + info.n_bytes]

    def load_tensor_torch(
        self,
        name: str,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Load and dequantize tensor to PyTorch row-major shape `reversed(info.dims)`."""
        info = self.tensors[name]
        raw = self.raw_tensor_bytes(name)
        py_shape = tuple(reversed(info.dims))
        t = dequantize_bytes_torch(raw, info.qtype, py_shape, device=device, dtype=dtype)
        return t


_FP8_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_MXFP4_LUT_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def decode_fp8_e4m3_torch(
    fp8_u8: torch.Tensor,
    scales_f32: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact bit-for-bit decode of `comp_kv_20_fp8` `[..., D]` * `comp_kv_20_scale` `[...]`."""
    dev = fp8_u8.device
    lut = _FP8_LUT_CACHE.get(dev)
    if lut is None:
        lut = torch.from_numpy(FP8_E4M3_LUT_NP).to(device=dev, dtype=torch.float32)
        _FP8_LUT_CACHE[dev] = lut
    vals = lut[fp8_u8.to(torch.long)] * scales_f32.to(torch.float32).unsqueeze(-1)
    return vals.to(dtype)


def dequantize_bytes_torch(
    raw: bytes | memoryview | np.ndarray,
    qtype: int,
    shape: tuple[int, ...],
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized GPU/CPU GGUF block dequantizer matching `airig-gguf` bit-for-bit."""
    arr_u8 = np.frombuffer(raw, dtype=np.uint8)
    if qtype == GGML_TYPE_F32:
        t = torch.from_numpy(arr_u8.view(np.float32).copy()).to(device=device, dtype=dtype)
        return t.view(shape)
    if qtype == GGML_TYPE_F16:
        t = torch.from_numpy(arr_u8.view(np.float16).copy()).to(device=device, dtype=dtype)
        return t.view(shape)
    if qtype == GGML_TYPE_BF16:
        u16 = torch.from_numpy(arr_u8.view(np.uint16).copy()).to(device=device)
        t = u16.view(torch.bfloat16).to(dtype)
        return t.view(shape)

    t_u8 = torch.from_numpy(arr_u8.copy()).to(device=device)
    if qtype == GGML_TYPE_Q8_0:
        # 34 bytes per 32 elements: fp16 d (2B) + 32 x int8
        blks = t_u8.view(-1, 34)
        d = blks[:, :2].contiguous().view(torch.float16).to(torch.float32)  # [N, 1]
        qs = blks[:, 2:].view(torch.int8).to(torch.float32)  # [N, 32]
        out = (d * qs).to(dtype)
        return out.view(shape)

    if qtype == GGML_TYPE_MXFP4:
        # 17 bytes per 32 elements: E8M0-half scale (1B) + 16 packed bytes (lo -> 0..15, hi -> 16..31)
        return dequant_mxfp4_packed_torch(t_u8, shape, dtype=dtype)

    if qtype == GGML_TYPE_Q4_K:
        # 144 bytes per 256 elements: d(f16), dmin(f16), scales(12B), qs(128B)
        blks = t_u8.view(-1, 144)
        n_b = blks.shape[0]
        d = blks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [N, 1]
        dmin = blks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)  # [N, 1]
        sc = blks[:, 4:16].to(torch.int32)  # [N, 12]
        qs = blks[:, 16:144]  # [N, 128]

        scales = torch.empty((n_b, 8), device=t_u8.device, dtype=torch.float32)
        mins = torch.empty((n_b, 8), device=t_u8.device, dtype=torch.float32)
        scales[:, 0:4] = (sc[:, 0:4] & 63).to(torch.float32)
        mins[:, 0:4] = (sc[:, 4:8] & 63).to(torch.float32)
        scales[:, 4:8] = ((sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)).to(torch.float32)
        mins[:, 4:8] = ((sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)).to(torch.float32)

        qs4 = qs.view(n_b, 4, 32)
        q_lo = (qs4 & 0x0F).to(torch.float32)  # [N, 4, 32]
        q_hi = (qs4 >> 4).to(torch.float32)  # [N, 4, 32]
        s_even = (d * scales[:, 0::2]).unsqueeze(-1)  # [N, 4, 1]
        m_even = (dmin * mins[:, 0::2]).unsqueeze(-1)
        s_odd = (d * scales[:, 1::2]).unsqueeze(-1)
        m_odd = (dmin * mins[:, 1::2]).unsqueeze(-1)
        y_even = s_even * q_lo - m_even
        y_odd = s_odd * q_hi - m_odd
        out = torch.cat([y_even, y_odd], dim=-1).reshape(-1).to(dtype)
        return out.view(shape)

    if qtype == GGML_TYPE_Q6_K:
        # 210 bytes per 256 elements: ql(128B), qh(64B), scales(16B int8), d(2B fp16)
        blks = t_u8.view(-1, 210)
        n_b = blks.shape[0]
        ql = blks[:, 0:128].view(n_b, 2, 64).to(torch.int32)
        qh = blks[:, 128:192].view(n_b, 2, 32).to(torch.int32)
        sc = blks[:, 192:208].view(torch.int8).to(torch.float32).view(n_b, 2, 8)
        d = blks[:, 208:210].contiguous().view(torch.float16).to(torch.float32).view(n_b, 1, 1)

        ql0 = ql[:, :, 0:32]
        ql1 = ql[:, :, 32:64]
        q1 = ((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32
        q2 = ((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32
        q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32
        q4 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32

        def _apply_sc(q_sub: torch.Tensor, sc_pair: torch.Tensor) -> torch.Tensor:
            q_rs = q_sub.view(n_b, 2, 2, 16).to(torch.float32)
            return (d.unsqueeze(-1) * sc_pair.unsqueeze(-1) * q_rs).view(n_b, 2, 32)

        y1 = _apply_sc(q1, sc[:, :, 0:2])
        y2 = _apply_sc(q2, sc[:, :, 2:4])
        y3 = _apply_sc(q3, sc[:, :, 4:6])
        y4 = _apply_sc(q4, sc[:, :, 6:8])
        out = torch.cat([y1, y2, y3, y4], dim=-1).reshape(-1).to(dtype)
        return out.view(shape)

    raise ValueError(f"Unsupported GGUF qtype={qtype} for shape={shape}")


def dequant_mxfp4_packed_torch(
    packed_u8: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast on-GPU MXFP4 (`17 B / 32 weights`) dequantization with cached per-device LUTs."""
    dev = packed_u8.device
    cached = _MXFP4_LUT_CACHE.get(dev)
    if cached is None:
        e8_lut = torch.from_numpy(E8M0_HALF_LUT_NP).to(device=dev, dtype=torch.float32)
        kv_lut = torch.from_numpy(KVALUES_MXFP4_NP).to(device=dev, dtype=torch.float32)
        _MXFP4_LUT_CACHE[dev] = (e8_lut, kv_lut)
    else:
        e8_lut, kv_lut = cached
    blks = packed_u8.reshape(-1, 17)
    d = e8_lut[blks[:, 0].to(torch.long)].unsqueeze(-1)  # [N, 1]
    qs = blks[:, 1:17]
    lo = kv_lut[(qs & 0x0F).to(torch.long)]
    hi = kv_lut[(qs >> 4).to(torch.long)]
    out = (d * torch.cat([lo, hi], dim=-1)).to(dtype)
    return out.view(shape)


def quantize_q8_0_bytes(t_f32: torch.Tensor) -> bytes:
    """Vectorized GPU/CPU Q8_0 encoder (`34 B / 32 weights`) matching `airig-gguf`."""
    x = t_f32.detach().to(torch.float32).contiguous().view(-1, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    d_f16 = (amax / 127.0).to(torch.float16)
    d = d_f16.to(torch.float32)
    inv_d = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
    qs = torch.clamp(torch.round(x * inv_d), -127, 127).to(torch.int8)
    d_bytes = d_f16.cpu().numpy().view(np.uint8).reshape(-1, 2)
    q_bytes = qs.cpu().numpy().view(np.uint8).reshape(-1, 32)
    packed = np.concatenate([d_bytes, q_bytes], axis=1)
    return packed.tobytes()


def quantize_mxfp4_bytes(t_f32: torch.Tensor, device: torch.device | str = "cuda") -> bytes:
    """Exact 5-exponent MSE-optimal MXFP4 encoder (`17 B / 32 weights`) matching `airig-gguf`."""
    x_all = t_f32.detach().to(device=device, dtype=torch.float32).contiguous().view(-1, 32)
    e8_lut = torch.from_numpy(E8M0_HALF_LUT_NP).to(device=device, dtype=torch.float32)
    kv_lut = torch.from_numpy(KVALUES_MXFP4_NP).to(device=device, dtype=torch.float32)  # [16]

    n_blks = x_all.shape[0]
    out_np = np.zeros((n_blks, 17), dtype=np.uint8)
    chunk = 262_144  # ~8.4M weights per GPU batch

    for b0 in range(0, n_blks, chunk):
        x = x_all[b0 : b0 + chunk]  # [M, 32]
        m = x.shape[0]
        max_abs = x.abs().amax(dim=-1)  # [M]
        nz = max_abs > 0.0
        ideal_exp = torch.clamp(
            torch.ceil(torch.log2(torch.clamp(max_abs / 12.0, min=1e-38))).to(torch.int32) + 128,
            0,
            254,
        )  # [M]

        best_err = torch.full((m,), float("inf"), device=device, dtype=torch.float32)
        best_e = ideal_exp.to(torch.uint8)
        best_q = torch.zeros((m, 32), device=device, dtype=torch.uint8)

        for delta in (-3, -2, -1, 0, 1):
            cand_e = torch.clamp(ideal_exp + delta, 0, 254)  # [M]
            d = e8_lut[cand_e.to(torch.long)].unsqueeze(-1)  # [M, 1]
            scaled = x / torch.clamp(d, min=1e-38)  # [M, 32]
            # Nearest nibble in `kv_lut` (`[M, 32, 16]` distance)
            diffs_n = (scaled.unsqueeze(-1) - kv_lut.view(1, 1, 16)).abs()
            q_idx = diffs_n.argmin(dim=-1).to(torch.uint8)  # [M, 32]
            recon = d * kv_lut[q_idx.to(torch.long)]
            err = ((x - recon) ** 2).sum(dim=-1)  # [M]
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_e = torch.where(better, cand_e.to(torch.uint8), best_e)
            best_q = torch.where(better.unsqueeze(-1), q_idx, best_q)

        best_e = torch.where(nz, best_e, torch.zeros_like(best_e))
        best_q = torch.where(nz.unsqueeze(-1), best_q, torch.zeros_like(best_q))
        packed_q = (best_q[:, 0:16] & 0x0F) | ((best_q[:, 16:32] & 0x0F) << 4)
        blk_u8 = torch.cat([best_e.unsqueeze(-1), packed_q], dim=-1)
        out_np[b0 : b0 + m] = blk_u8.cpu().numpy()

    return out_np.tobytes()


def encode_tensor_gguf_bytes(
    t: torch.Tensor,
    qtype: int,
    device: torch.device | str = "cuda",
) -> bytes:
    if qtype == GGML_TYPE_F32:
        return t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()
    if qtype == GGML_TYPE_F16:
        return t.detach().to(torch.float16).cpu().contiguous().numpy().tobytes()
    if qtype == GGML_TYPE_BF16:
        bf = t.detach().to(torch.bfloat16).cpu().contiguous()
        return bf.view(torch.uint16).numpy().tobytes()
    if qtype == GGML_TYPE_Q8_0:
        return quantize_q8_0_bytes(t)
    if qtype == GGML_TYPE_MXFP4:
        return quantize_mxfp4_bytes(t, device=device)
    raise ValueError(f"Unsupported GGUF output qtype={qtype}")


def write_gguf_v3(
    out_path: str | Path,
    meta_entries: list[GgufMetaEntry],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write an aligned GGUF v3 file (`dims` in GGUF `(ne0, ne1, ...)` order)."""
    scalar_fmts = GgufReader._SCALAR_FMTS

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_val(vtype: int, val: Any, elem_t: int | None) -> bytes:
        if vtype in scalar_fmts:
            return struct.pack(scalar_fmts[vtype], val)
        if vtype == 8:
            return _pack_str(str(val))
        if vtype == 9:
            assert elem_t is not None
            if isinstance(val, (bytes, bytearray, memoryview)):
                sz = struct.calcsize(scalar_fmts[elem_t])
                alen = len(val) // sz
                return struct.pack("<IQ", elem_t, alen) + bytes(val)
            alen = len(val)
            hdr = struct.pack("<IQ", elem_t, alen)
            if elem_t in scalar_fmts:
                fmt = scalar_fmts[elem_t]
                return hdr + struct.pack(f"<{alen}{fmt[1:]}", *val)
            return hdr + b"".join(_pack_val(elem_t, item, None) for item in val)
        raise ValueError(f"Unsupported meta vtype={vtype}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(meta_entries)))
        for me in meta_entries:
            f.write(_pack_str(me.key))
            f.write(struct.pack("<I", me.vtype))
            f.write(_pack_val(me.vtype, me.value, me.elem_type))

        rel_off = 0
        rel_offsets: list[int] = []
        for name, dims, qtype, payload in tensors:
            rel_off = ((rel_off + alignment - 1) // alignment) * alignment
            rel_offsets.append(rel_off)
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", qtype, rel_off))
            rel_off += len(payload)

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        if data_start > pos:
            f.write(b"\x00" * (data_start - pos))

        cur_rel = 0
        for (_, _, _, payload), target_rel in zip(tensors, rel_offsets):
            if target_rel > cur_rel:
                f.write(b"\x00" * (target_rel - cur_rel))
                cur_rel = target_rel
            f.write(payload)
            cur_rel += len(payload)
        os.fsync(f.fileno())
