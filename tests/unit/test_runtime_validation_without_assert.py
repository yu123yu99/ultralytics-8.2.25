import pytest

from yolov8.attention_modules.attention_fcanet import get_dct_weights
from yolov8.attention_modules.attention_shuffle import ShuffleAttention
from yolov8.models.layers.advanced_modules import RepConv as AdvancedRepConv
from yolov8.models.modules.conv import RepConv, SpatialAttention
from yolov8.models.modules.transformer import AIFI
from yolov8.models.yolov8.modules import make_anchors


def test_frequency_selector_rejects_unknown_method():
    with pytest.raises(ValueError, match="不支持的频率选择方法"):
        get_dct_weights(8, 8, 16, "unknown")


def test_low_frequency_selector_requires_square_feature_map():
    with pytest.raises(ValueError, match="square feature map"):
        get_dct_weights(8, 4, 16, "low4")


@pytest.mark.parametrize("groups", [0, 3])
def test_shuffle_attention_rejects_invalid_groups(groups):
    with pytest.raises(ValueError, match="positive groups"):
        ShuffleAttention(channels=8, groups=groups)


def test_repconv_variants_reject_unsupported_kernel_geometry():
    with pytest.raises(ValueError, match="kernel size 3"):
        RepConv(8, 8, k=5, p=2)
    with pytest.raises(ValueError, match="kernel size 3"):
        AdvancedRepConv(8, 8, k=5, p=2)


def test_spatial_attention_rejects_unsupported_kernel():
    with pytest.raises(ValueError, match="kernel size"):
        SpatialAttention(kernel_size=5)


def test_position_embedding_rejects_incompatible_dimension():
    with pytest.raises(ValueError, match="divisible by 4"):
        AIFI.build_2d_sincos_position_embedding(2, 2, embed_dim=6)


def test_make_anchors_rejects_empty_and_mismatched_features():
    with pytest.raises(ValueError, match="at least one"):
        make_anchors([], [])
    with pytest.raises(ValueError, match="does not match strides"):
        make_anchors([object()], [8, 16])
