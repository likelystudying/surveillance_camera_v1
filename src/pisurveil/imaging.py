"""Image operations used by the detectors and the recorder, in plain numpy.

OpenCV is the usual choice on a Pi, but everything the pipeline needs is
small enough to write directly: greyscale conversion, block downscaling, a
separable Gaussian blur, binary morphology, connected-component labelling,
polygon rasterisation and some drawing for overlays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ITU-R BT.601 luma weights.
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB uint8 -> float32 grey in [0, 255]."""
    if image.ndim == 2:
        return image.astype(np.float32)
    return image.astype(np.float32) @ LUMA


def downscale(gray: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping ``factor`` x ``factor`` blocks; edges are cropped."""
    if factor <= 1:
        return gray
    h, w = gray.shape[:2]
    h2, w2 = h // factor, w // factor
    if h2 == 0 or w2 == 0:
        raise ValueError(f"image {w}x{h} too small for downscale factor {factor}")
    cropped = gray[: h2 * factor, : w2 * factor]
    return cropped.reshape(h2, factor, w2, factor, *gray.shape[2:]).mean(axis=(1, 3))


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _convolve_axis(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(img, pad, mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    n = img.shape[axis]
    for i, weight in enumerate(kernel):
        out += weight * np.take(padded, np.arange(i, i + n), axis=axis)
    return out


def gaussian_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication; ``sigma <= 0`` is a no-op."""
    if sigma <= 0:
        return gray.astype(np.float32)
    k = gaussian_kernel(sigma)
    return _convolve_axis(_convolve_axis(gray.astype(np.float32), k, 0), k, 1)


def _shifted_reduce(mask: np.ndarray, radius: int, op: str) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    fill = op == "min"
    padded = np.pad(mask, radius, mode="constant", constant_values=fill)
    h, w = mask.shape
    out = np.full(mask.shape, fill, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            window = padded[dy : dy + h, dx : dx + w]
            out = (out & window) if fill else (out | window)
    return out


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Binary dilation with a square structuring element."""
    return _shifted_reduce(mask.astype(bool), radius, "max")


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Binary erosion with a square structuring element; outside counts as set."""
    return _shifted_reduce(mask.astype(bool), radius, "min")


def morph_open(mask: np.ndarray, radius: int) -> np.ndarray:
    """Erode then dilate: removes specks smaller than the element."""
    return dilate(erode(mask, radius), radius) if radius > 0 else mask.astype(bool)


def morph_close(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate then erode: fills small holes and joins nearby fragments."""
    return erode(dilate(mask, radius), radius) if radius > 0 else mask.astype(bool)


@dataclass(frozen=True)
class Region:
    """One connected component of a binary mask."""

    label: int
    area: int
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive
    cx: float
    cy: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def scaled(self, factor: int) -> "Region":
        return Region(
            self.label,
            self.area * factor * factor,
            self.x0 * factor,
            self.y0 * factor,
            self.x1 * factor,
            self.y1 * factor,
            (self.cx + 0.5) * factor - 0.5,
            (self.cy + 0.5) * factor - 0.5,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "area": self.area,
            "box": [self.x0, self.y0, self.x1, self.y1],
            "centroid": [round(self.cx, 2), round(self.cy, 2)],
        }


def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], row, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def label_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label connected components; returns ``(labels, count)``, 0 is background.

    Works on horizontal runs rather than pixels: each run is unioned with the
    overlapping runs of the previous row, so the Python loop is over runs,
    which is far fewer than pixels for typical motion masks.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = mask.astype(bool)
    h, w = mask.shape
    parent: list[int] = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    reach = 1 if connectivity == 8 else 0
    runs_by_row: list[list[tuple[int, int, int]]] = []
    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        current = []
        for start, end in _row_runs(mask[y]):
            label = len(parent)
            parent.append(label)
            for pstart, pend, plabel in prev:
                if pstart < end + reach and start < pend + reach:
                    ra, rb = find(label), find(plabel)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
            current.append((start, end, label))
        runs_by_row.append(current)
        prev = current

    roots: dict[int, int] = {}
    labels = np.zeros((h, w), dtype=np.int32)
    for y, runs in enumerate(runs_by_row):
        for start, end, label in runs:
            root = find(label)
            final = roots.setdefault(root, len(roots) + 1)
            labels[y, start:end] = final
    return labels, len(roots)


def regions(mask: np.ndarray, min_area: int = 1) -> list[Region]:
    """Connected components of ``mask`` with at least ``min_area`` pixels, largest first."""
    labels, count = label_components(mask)
    if count == 0:
        return []
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=count + 1)
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    out = []
    for k in range(1, count + 1):
        if areas[k] < min_area:
            continue
        sel = lab == k
        kx, ky = xs[sel], ys[sel]
        out.append(
            Region(
                k,
                int(areas[k]),
                int(kx.min()),
                int(ky.min()),
                int(kx.max()) + 1,
                int(ky.max()) + 1,
                float(kx.mean()),
                float(ky.mean()),
            )
        )
    out.sort(key=lambda r: (-r.area, r.label))
    return out


def polygon_mask(points: list[tuple[float, float]] | tuple, width: int, height: int) -> np.ndarray:
    """Rasterise a polygon given in normalised ``[0, 1]`` coordinates.

    Uses the even-odd rule at pixel centres, vectorised over the whole grid
    one edge at a time.
    """
    pts = np.asarray(points, dtype=np.float64) * np.array([width, height])
    ys, xs = np.mgrid[0:height, 0:width]
    px, py = xs + 0.5, ys + 0.5
    inside = np.zeros((height, width), dtype=bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if y1 == y2:
            continue
        crosses = (y1 > py) != (y2 > py)
        x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (px < x_at)
    return inside


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two ``(x0, y0, x1, y1)`` boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def draw_box(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int] = (255, 64, 0),
    thickness: int = 1,
) -> np.ndarray:
    """Draw a rectangle outline in place and return the image."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return image
    t = max(1, thickness)
    image[y0 : min(y0 + t, y1), x0:x1] = color
    image[max(y1 - t, y0) : y1, x0:x1] = color
    image[y0:y1, x0 : min(x0 + t, x1)] = color
    image[y0:y1, max(x1 - t, x0) : x1] = color
    return image


def apply_mask(image: np.ndarray, mask: np.ndarray, value: int = 0) -> np.ndarray:
    """Return a copy with ``mask`` pixels set to ``value``."""
    out = image.copy()
    out[mask] = value
    return out


def resize_nearest(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize; good enough for thumbnails."""
    h, w = image.shape[:2]
    ys = (np.arange(height) * h / height).astype(int)
    xs = (np.arange(width) * w / width).astype(int)
    return image[ys][:, xs]


def contact_sheet(frames: list[np.ndarray], columns: int = 4, tile_width: int = 80) -> np.ndarray:
    """Tile up to ``columns * rows`` frames into one RGB image for event previews."""
    if not frames:
        raise ValueError("no frames to tile")
    h, w = frames[0].shape[:2]
    tile_height = max(1, int(round(tile_width * h / w)))
    columns = max(1, min(columns, len(frames)))
    rows = (len(frames) + columns - 1) // columns
    sheet = np.zeros((rows * tile_height, columns * tile_width, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, columns)
        tile = resize_nearest(frame, tile_width, tile_height)
        if tile.ndim == 2:
            tile = np.repeat(tile[:, :, None], 3, axis=2)
        sheet[r * tile_height : (r + 1) * tile_height, c * tile_width : (c + 1) * tile_width] = tile
    return sheet


def mean_brightness(image: np.ndarray) -> float:
    """Mean luma in [0, 1]."""
    return float(to_gray(image).mean()) / 255.0
