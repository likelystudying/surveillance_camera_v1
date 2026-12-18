"""Minimal PNG encoder and decoder for 8-bit RGB and grayscale images.

Pillow is not required on the Pi, and the recorder only
needs lossless 8-bit images, so a small zlib-based codec is enough. The
encoder writes filter type 0 for every row; the decoder handles all five PNG
filter types so files written by other tools can be read back.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPES = {0: 1, 2: 3}  # grayscale, truecolour -> channels


class PngError(ValueError):
    """Raised for malformed or unsupported PNG data."""


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def encode_png(image: np.ndarray, text: dict[str, str] | None = None, level: int = 6) -> bytes:
    """Encode a uint8 ``(H, W)`` or ``(H, W, 3)`` array as PNG bytes."""
    if image.dtype != np.uint8:
        raise PngError("only uint8 images are supported")
    if image.ndim == 2:
        color_type, channels = 0, 1
    elif image.ndim == 3 and image.shape[2] == 3:
        color_type, channels = 2, 3
    else:
        raise PngError(f"unsupported image shape {image.shape}")
    height, width = image.shape[:2]
    if width == 0 or height == 0:
        raise PngError("image must not be empty")
    rows = np.ascontiguousarray(image).reshape(height, width * channels)
    raw = np.zeros((height, width * channels + 1), dtype=np.uint8)
    raw[:, 1:] = rows
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    out = [PNG_SIGNATURE, _chunk(b"IHDR", ihdr)]
    for key, value in (text or {}).items():
        out.append(_chunk(b"tEXt", key.encode("latin-1") + b"\x00" + value.encode("latin-1", "replace")))
    out.append(_chunk(b"IDAT", zlib.compress(raw.tobytes(), level)))
    out.append(_chunk(b"IEND", b""))
    return b"".join(out)


def _paeth(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    p = a.astype(np.int16) + b - c
    pa, pb, pc = np.abs(p - a), np.abs(p - b), np.abs(p - c)
    return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c)).astype(np.uint8)


def _unfilter(data: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    stride = width * bpp
    expected = height * (stride + 1)
    if len(data) != expected:
        raise PngError(f"decompressed size {len(data)} != expected {expected}")
    buf = np.frombuffer(data, dtype=np.uint8).reshape(height, stride + 1)
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(height):
        ftype = buf[y, 0]
        line = buf[y, 1:].copy()
        if ftype == 0:
            pass
        elif ftype == 2:
            line = (line + prev).astype(np.uint8)
        elif ftype in (1, 3, 4):
            # Sub, Average and Paeth depend on already-decoded bytes on the left,
            # so decode byte by byte in pixel-sized groups.
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                up = prev[x]
                upleft = prev[x - bpp] if x >= bpp else 0
                if ftype == 1:
                    pred = left
                elif ftype == 3:
                    pred = (int(left) + int(up)) // 2
                else:
                    pred = int(_paeth(np.uint8(left), np.uint8(up), np.uint8(upleft)))
                line[x] = (int(line[x]) + int(pred)) & 0xFF
        else:
            raise PngError(f"unknown filter type {ftype}")
        out[y] = line
        prev = line
    return out


def decode_png(blob: bytes) -> tuple[np.ndarray, dict[str, str]]:
    """Decode PNG bytes into ``(image, text_chunks)``."""
    if not blob.startswith(PNG_SIGNATURE):
        raise PngError("not a PNG file")
    pos = len(PNG_SIGNATURE)
    header = None
    idat = []
    text: dict[str, str] = {}
    while pos < len(blob):
        if pos + 8 > len(blob):
            raise PngError("truncated chunk header")
        (length,) = struct.unpack(">I", blob[pos : pos + 4])
        kind = blob[pos + 4 : pos + 8]
        data = blob[pos + 8 : pos + 8 + length]
        crc_bytes = blob[pos + 8 + length : pos + 12 + length]
        if len(data) != length or len(crc_bytes) != 4:
            raise PngError("truncated chunk")
        if zlib.crc32(kind + data) & 0xFFFFFFFF != struct.unpack(">I", crc_bytes)[0]:
            raise PngError(f"CRC mismatch in {kind!r} chunk")
        pos += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            idat.append(data)
        elif kind == b"tEXt":
            key, _, value = data.partition(b"\x00")
            text[key.decode("latin-1")] = value.decode("latin-1")
        elif kind == b"IEND":
            break
    if header is None:
        raise PngError("missing IHDR")
    width, height, depth, color_type, _, _, interlace = header
    if depth != 8 or color_type not in _COLOR_TYPES or interlace != 0:
        raise PngError(f"unsupported PNG: depth={depth} color_type={color_type} interlace={interlace}")
    channels = _COLOR_TYPES[color_type]
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error as exc:
        raise PngError(f"corrupt image data: {exc}") from exc
    pixels = _unfilter(raw, width, height, channels)
    if channels == 1:
        return pixels.reshape(height, width), text
    return pixels.reshape(height, width, channels), text
