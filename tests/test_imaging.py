from __future__ import annotations

import numpy as np
import pytest

from pisurveil import imaging


def test_to_gray_weights():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[..., 0] = 255
    assert imaging.to_gray(img)[0, 0] == pytest.approx(0.299 * 255, rel=1e-4)
    grey = np.full((3, 3), 7, dtype=np.uint8)
    assert imaging.to_gray(grey).dtype == np.float32


def test_downscale_averages_blocks():
    g = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = imaging.downscale(g, 2)
    assert out.shape == (2, 2)
    assert out[0, 0] == pytest.approx((0 + 1 + 4 + 5) / 4)
    assert imaging.downscale(g, 1) is g


def test_downscale_crops_and_rejects_tiny():
    assert imaging.downscale(np.zeros((5, 7)), 2).shape == (2, 3)
    with pytest.raises(ValueError):
        imaging.downscale(np.zeros((3, 3)), 4)


def test_gaussian_kernel_normalised():
    k = imaging.gaussian_kernel(1.5)
    assert k.sum() == pytest.approx(1.0)
    assert len(k) % 2 == 1
    assert k[len(k) // 2] == k.max()


def test_blur_preserves_flat_image_and_mean():
    flat = np.full((10, 12), 100.0, dtype=np.float32)
    assert np.allclose(imaging.gaussian_blur(flat, 2.0), 100.0)
    spike = np.zeros((21, 21), dtype=np.float32)
    spike[10, 10] = 1000
    out = imaging.gaussian_blur(spike, 1.0)
    assert out.sum() == pytest.approx(1000, rel=1e-3)
    assert out[10, 10] < 1000
    assert out[10, 10] == out.max()


def test_blur_zero_sigma_is_noop():
    g = np.random.default_rng(0).random((5, 5)).astype(np.float32)
    assert np.array_equal(imaging.gaussian_blur(g, 0), g)


def test_dilate_and_erode():
    m = np.zeros((7, 7), dtype=bool)
    m[3, 3] = True
    d = imaging.dilate(m, 1)
    assert d.sum() == 9
    assert imaging.erode(d, 1).sum() == 1
    assert imaging.dilate(m, 0).sum() == 1


def test_erode_treats_outside_as_set():
    full = np.ones((4, 4), dtype=bool)
    assert imaging.erode(full, 1).all()


def test_open_removes_specks_close_fills_holes():
    m = np.zeros((20, 20), dtype=bool)
    m[2, 2] = True
    m[8:16, 8:16] = True
    opened = imaging.morph_open(m, 1)
    assert not opened[2, 2]
    assert opened[8:16, 8:16].all()
    m[11, 11] = False
    assert imaging.morph_close(m, 1)[11, 11]


def test_label_components_counts_and_connectivity():
    m = np.zeros((6, 6), dtype=bool)
    m[0, 0] = m[1, 1] = True  # diagonal neighbours
    m[4:6, 4:6] = True
    _, n8 = imaging.label_components(m, 8)
    _, n4 = imaging.label_components(m, 4)
    assert n8 == 2
    assert n4 == 3
    with pytest.raises(ValueError):
        imaging.label_components(m, 6)


def test_label_components_u_shape_merges():
    m = np.zeros((5, 5), dtype=bool)
    m[0:4, 0] = True
    m[0:4, 4] = True
    m[4, :] = True
    labels, n = imaging.label_components(m)
    assert n == 1
    assert set(np.unique(labels)) == {0, 1}


def test_label_components_matches_pixel_count():
    rng = np.random.default_rng(3)
    m = rng.random((30, 40)) > 0.7
    labels, n = imaging.label_components(m)
    assert (labels > 0).sum() == m.sum()
    assert labels.max() == n


def test_regions_sorted_and_filtered():
    m = np.zeros((20, 20), dtype=bool)
    m[1:3, 1:3] = True  # area 4
    m[10:15, 5:15] = True  # area 50
    rs = imaging.regions(m, min_area=5)
    assert len(rs) == 1
    r = rs[0]
    assert r.area == 50
    assert r.box == (5, 10, 15, 15)
    assert r.cx == pytest.approx(9.5)
    assert len(imaging.regions(m)) == 2
    assert imaging.regions(np.zeros((4, 4), dtype=bool)) == []


def test_region_scaled_and_dict():
    r = imaging.Region(1, 4, 1, 2, 3, 4, 1.5, 2.5)
    s = r.scaled(2)
    assert s.box == (2, 4, 6, 8)
    assert s.area == 16
    assert s.cx == pytest.approx(3.5)
    assert r.to_dict()["box"] == [1, 2, 3, 4]


def test_polygon_mask_square_and_triangle():
    sq = imaging.polygon_mask([(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)], 8, 8)
    assert sq.sum() == 16
    assert sq[3, 3] and not sq[0, 0]
    tri = imaging.polygon_mask([(0, 0), (1, 0), (0, 1)], 10, 10)
    assert 40 <= tri.sum() <= 55


def test_box_iou():
    assert imaging.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert imaging.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert imaging.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert imaging.box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_draw_box_outline_only():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    imaging.draw_box(img, (2, 2, 8, 8), (255, 0, 0))
    assert tuple(img[2, 5]) == (255, 0, 0)
    assert tuple(img[5, 5]) == (0, 0, 0)
    # Clipped and empty boxes do not raise.
    imaging.draw_box(img, (-5, -5, 3, 3))
    imaging.draw_box(img, (20, 20, 30, 30))


def test_apply_mask_copies():
    img = np.full((4, 4, 3), 9, dtype=np.uint8)
    m = np.zeros((4, 4), dtype=bool)
    m[0, 0] = True
    out = imaging.apply_mask(img, m)
    assert out[0, 0, 0] == 0 and img[0, 0, 0] == 9


def test_resize_and_contact_sheet():
    frames = [np.full((40, 80, 3), i * 20, dtype=np.uint8) for i in range(6)]
    sheet = imaging.contact_sheet(frames, columns=4, tile_width=40)
    assert sheet.shape == (2 * 20, 4 * 40, 3)
    assert sheet[0, 0, 0] == 0 and sheet[0, 40, 0] == 20
    assert sheet[25, 45, 0] == 100
    assert imaging.resize_nearest(frames[1], 10, 5).shape == (5, 10, 3)
    with pytest.raises(ValueError):
        imaging.contact_sheet([])


def test_contact_sheet_accepts_grey_tiles():
    sheet = imaging.contact_sheet([np.zeros((10, 10), dtype=np.uint8)], tile_width=10)
    assert sheet.shape == (10, 10, 3)


def test_mean_brightness():
    assert imaging.mean_brightness(np.full((4, 4, 3), 255, dtype=np.uint8)) == pytest.approx(1.0)
    assert imaging.mean_brightness(np.zeros((4, 4, 3), dtype=np.uint8)) == 0.0
