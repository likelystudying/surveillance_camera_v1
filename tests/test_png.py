from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from pisurveil.storage.png import PngError, _chunk, decode_png, encode_png, PNG_SIGNATURE


@pytest.mark.parametrize("shape", [(5, 7, 3), (6, 4), (1, 1, 3)])
def test_round_trip(shape):
    img = np.random.default_rng(1).integers(0, 256, size=shape, dtype=np.uint8)
    out, text = decode_png(encode_png(img, {"k": "v"}))
    assert np.array_equal(out, img)
    assert text == {"k": "v"}


def test_rejects_bad_input():
    with pytest.raises(PngError):
        encode_png(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(PngError):
        encode_png(np.zeros((2, 2, 4), dtype=np.uint8))
    with pytest.raises(PngError):
        encode_png(np.zeros((0, 2), dtype=np.uint8))
    with pytest.raises(PngError, match="not a PNG"):
        decode_png(b"hello")


def test_detects_crc_corruption():
    blob = bytearray(encode_png(np.zeros((3, 3, 3), dtype=np.uint8)))
    blob[-20] ^= 0xFF
    with pytest.raises(PngError):
        decode_png(bytes(blob))


def _png_with_filter(ftype: int, rows: list[list[int]]) -> bytes:
    h, w = len(rows), len(rows[0])
    raw = b"".join(bytes([ftype]) + bytes(r) for r in rows)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


def test_decodes_sub_and_up_filters():
    sub, _ = decode_png(_png_with_filter(1, [[10, 5, 5], [1, 1, 1]]))
    assert sub.tolist() == [[10, 15, 20], [1, 2, 3]]
    up, _ = decode_png(_png_with_filter(2, [[10, 20, 30], [1, 1, 1]]))
    assert up.tolist() == [[10, 20, 30], [11, 21, 31]]


def test_unknown_filter():
    with pytest.raises(PngError, match="filter"):
        decode_png(_png_with_filter(9, [[1, 2]]))
