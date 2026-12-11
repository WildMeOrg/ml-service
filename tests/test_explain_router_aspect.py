"""PairX explanations must keep each chip's aspect ratio (Wildbook#1748).

PairX draws on images the size of the square model input. Returning that
square made every non-square chip come back stretched.
"""
import asyncio
import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from app.models.miewid import MiewidModel, build_miewid_transform
from app.routers import explain_router

RED = (255, 0, 0)
BLUE = (0, 0, 255)


def _miewid_stub():
    m = MagicMock(spec=MiewidModel)
    m.inference_lock = threading.RLock()
    m.preprocess = build_miewid_transform((440, 440))
    m.supports_pairx = True
    return m


def _fake_explain(t1, t2, imgs1, imgs2, *a, **k):
    # Same layout as pairx: [img1 | img2] on top, colour maps below.
    out = []
    for i1, i2 in zip(imgs1, imgs2):
        row = np.concatenate([i1, i2], axis=1)
        out.append(np.concatenate([row, row], axis=0))
    return out


def _explain(tmp_path, frame, bb1, bb2, vis_type="lines_and_colors"):
    path = tmp_path / "img.png"
    Image.fromarray(frame).save(path)
    model = _miewid_stub()
    img1, t1 = asyncio.run(explain_router.process_image(
        str(path), bb1, 0.0, False, model, "cpu"))
    img2, t2 = asyncio.run(explain_router.process_image(
        str(path), bb2, 0.0, False, model, "cpu"))

    fake_model = MagicMock()
    fake_model.named_modules.return_value = [("backbone.blocks.3", MagicMock())]
    with patch.object(explain_router, "explain", _fake_explain):
        [vis] = explain_router.run_pairx(
            [t1], [t2], [img1], [img2], fake_model, "backbone.blocks.3",
            k_lines=0, k_colors=0, visualization_type=vis_type)
    return img1, vis


@pytest.mark.parametrize("vis_type, rows", [
    ("lines_and_colors", 2), ("only_lines", 1), ("only_colors", 1)])
def test_visualization_keeps_chip_aspect_ratio(tmp_path, vis_type, rows):
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[:, :170] = RED
    frame[:, 180:] = BLUE

    # 160x40 red chip (4:1) against a 50x100 blue chip (1:2).
    _, vis = _explain(tmp_path, frame, [10, 20, 160, 40], [200, 0, 50, 100], vis_type)

    # Height stays at the model input, each half takes its chip's ratio.
    assert vis.shape == (440 * rows, 440 * 4 + 440 // 2, 3)
    assert (vis[:, :440 * 4] == RED).all()
    assert (vis[:, 440 * 4:] == BLUE).all()


def test_extreme_bbox_output_width_is_capped(tmp_path):
    frame = np.full((10, 4000, 3), 90, np.uint8)

    img1, vis = _explain(tmp_path, frame, [0, 0, 4000, 1], [0, 0, 4000, 1])

    assert max(img1.shape[:2]) == 440 * explain_router.MAX_ASPECT
    assert vis.shape == (880, 2 * 440 * explain_router.MAX_ASPECT, 3)


def test_large_chip_keeps_short_side_detail(tmp_path):
    """Downscaling must stop at the model input on the short side; going
    further throws away detail PairX then stretches back up."""
    frame = np.full((1000, 3400, 3), 90, np.uint8)

    img1, _ = _explain(tmp_path, frame, [100, 100, 3200, 800], [100, 100, 3200, 800])

    assert img1.shape[:2] == (440, 1760)


def test_display_is_a_copy_not_a_view_of_the_frame(tmp_path):
    path = tmp_path / "img.png"
    Image.fromarray(np.full((200, 300, 3), 90, np.uint8)).save(path)
    frames = []
    real = explain_router.get_chip_from_img

    def recording(img, bbox, theta):
        frames.append(img)
        return real(img, bbox, theta)

    with patch.object(explain_router, "get_chip_from_img", recording):
        display, _ = asyncio.run(explain_router.process_image(
            str(path), [10, 20, 50, 40], 0.0, False, _miewid_stub(), "cpu"))

    assert not np.shares_memory(display, frames[0])
