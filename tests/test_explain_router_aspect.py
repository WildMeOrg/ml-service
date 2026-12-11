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


@pytest.mark.parametrize("vis_type, rows", [
    ("lines_and_colors", 2), ("only_lines", 1), ("only_colors", 1)])
def test_visualization_keeps_chip_aspect_ratio(tmp_path, vis_type, rows):
    path = tmp_path / "img.png"
    Image.fromarray(np.full((200, 300, 3), 90, np.uint8)).save(path)
    model = _miewid_stub()

    # 160x40 chip (4:1) against a 50x100 chip (1:2).
    img1, t1 = asyncio.run(explain_router.process_image(
        str(path), [10, 20, 160, 40], 0.0, False, model, "cpu"))
    img2, t2 = asyncio.run(explain_router.process_image(
        str(path), [0, 0, 50, 100], 0.0, False, model, "cpu"))

    fake_model = MagicMock()
    fake_model.named_modules.return_value = [("backbone.blocks.3", MagicMock())]
    with patch.object(explain_router, "explain", _fake_explain):
        [vis] = explain_router.run_pairx(
            [t1], [t2], [img1], [img2], fake_model, "backbone.blocks.3",
            k_lines=0, k_colors=0, visualization_type=vis_type)

    # Height stays at the model input, each half takes its chip's ratio.
    assert vis.shape == (440 * rows, 440 * 4 + 440 // 2, 3)
