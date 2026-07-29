import inspect

import torch

from yolov8.models.modules.block import HGBlock
from yolov8.models.modules.conv import LightConv
from yolov8.models.modules.head import RTDETRDecoder
from yolov8.models.modules.transformer import (
    DeformableTransformerDecoderLayer,
    TransformerEncoderLayer,
)
from yolov8.models.yolov5.backend import DetectMultiBackend_YOLOv5


def test_default_activation_modules_are_isolated_between_instances() -> None:
    first_light = LightConv(4, 4)
    second_light = LightConv(4, 4)
    assert first_light.conv2.act is not second_light.conv2.act

    first_hg = HGBlock(4, 4, 8, n=1)
    second_hg = HGBlock(4, 4, 8, n=1)
    assert first_hg.m[0].act is not second_hg.m[0].act

    first_encoder = TransformerEncoderLayer(8, cm=16, num_heads=2)
    second_encoder = TransformerEncoderLayer(8, cm=16, num_heads=2)
    assert first_encoder.act is not second_encoder.act

    first_decoder = DeformableTransformerDecoderLayer(
        d_model=8,
        n_heads=2,
        d_ffn=16,
        n_levels=1,
        n_points=2,
    )
    second_decoder = DeformableTransformerDecoderLayer(
        d_model=8,
        n_heads=2,
        d_ffn=16,
        n_levels=1,
        n_points=2,
    )
    assert first_decoder.act is not second_decoder.act


def test_rt_detr_decoder_default_activation_is_isolated() -> None:
    first = RTDETRDecoder(nc=2, ch=(8,), hd=8, nq=4, ndp=2, nh=2, ndl=1, d_ffn=16)
    second = RTDETRDecoder(nc=2, ch=(8,), hd=8, nq=4, ndp=2, nh=2, ndl=1, d_ffn=16)

    assert first.decoder.layers[0].act is not second.decoder.layers[0].act


def test_default_activation_forward_shapes_remain_compatible() -> None:
    convolution_output = LightConv(4, 6)(torch.randn(1, 4, 8, 8))
    encoder_output = TransformerEncoderLayer(8, cm=16, num_heads=2)(
        torch.randn(1, 4, 8)
    )

    assert convolution_output.shape == (1, 6, 8, 8)
    assert encoder_output.shape == (1, 4, 8)


def test_yolov5_backend_device_default_is_created_at_call_time() -> None:
    parameter = inspect.signature(DetectMultiBackend_YOLOv5).parameters["device"]

    assert parameter.default is None
