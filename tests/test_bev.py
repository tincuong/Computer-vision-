"""Tests for Bird's Eye View (BEV) Map Generation."""

import numpy as np
import pytest

from scene_understanding.bev import generate_bev_map


def test_generate_bev_map_shape_and_type(tmp_path):
    h, w = 128, 256
    seg_mask = np.zeros((h, w), dtype=np.int64)
    # road at bottom half
    seg_mask[64:, :] = 0
    # car in middle
    seg_mask[70:90, 100:150] = 13

    metric_depth = np.ones((h, w), dtype=np.float32) * 15.0

    save_file = tmp_path / "test_bev.png"
    bev = generate_bev_map(
        seg_mask,
        metric_depth,
        grid_size=400,
        save_path=str(save_file),
    )

    assert isinstance(bev, np.ndarray)
    assert bev.shape == (400, 400, 3)
    assert bev.dtype == np.uint8
    assert save_file.is_file()
    assert save_file.stat().st_size > 0
