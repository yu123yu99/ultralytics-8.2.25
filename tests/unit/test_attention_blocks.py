from __future__ import annotations

import pytest
import torch

from yolov8.attention_modules.attention_bam import BAMBlock
from yolov8.attention_modules.attention_ca import CABlock
from yolov8.attention_modules.attention_cbam import CBAMBlock
from yolov8.attention_modules.attention_crisscross import CrissCrossBlock
from yolov8.attention_modules.attention_eca import ECABlock
from yolov8.attention_modules.attention_ema import EMABlock
from yolov8.attention_modules.attention_fcanet import FcaBlock
from yolov8.attention_modules.attention_gam import GAMBlock
from yolov8.attention_modules.attention_nam import NAMBlock
from yolov8.attention_modules.attention_nonlocal import NonLocalBlock
from yolov8.attention_modules.attention_psa import PSABlock
from yolov8.attention_modules.attention_se import SEBlock
from yolov8.attention_modules.attention_shuffle import ShuffleBlock
from yolov8.attention_modules.attention_simam import SimAMBlock
from yolov8.attention_modules.attention_sknet import SKBlock
from yolov8.attention_modules.attention_triplet import TripletBlock


ATTENTION_BLOCKS = [
    BAMBlock,
    CABlock,
    CBAMBlock,
    CrissCrossBlock,
    ECABlock,
    EMABlock,
    FcaBlock,
    GAMBlock,
    NAMBlock,
    NonLocalBlock,
    PSABlock,
    SEBlock,
    ShuffleBlock,
    SimAMBlock,
    SKBlock,
    TripletBlock,
]


@pytest.mark.parametrize("block_cls", ATTENTION_BLOCKS)
def test_attention_blocks_preserve_shape_and_gradients(block_cls) -> None:
    block = block_cls(32)
    x = torch.randn(2, 32, 8, 8, requires_grad=True)

    y = block(x)
    y.mean().backward()

    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_simam_block_handles_single_pixel_feature_maps() -> None:
    block = SimAMBlock(4)
    x = torch.randn(1, 4, 1, 1)

    y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()
