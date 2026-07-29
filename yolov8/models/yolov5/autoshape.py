#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv5 AutoShape和Detections模块

本模块提供:
- AutoShape: 输入鲁棒性包装器,支持多种输入格式(cv2/np/PIL/torch)
- Detections: 检测结果容器类,提供多种格式输出和可视化功能

从yolov8/models/common.py提取 (第500-723行)
"""

import cv2
import math
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from copy import copy
from pathlib import Path
from PIL import Image, ImageOps
from torch.cuda import amp

from .backend import DetectMultiBackend_YOLOv5

_YOLOV5_IMPORT_ERROR: ImportError | None = None

# YOLOv5特定导入 (仅在使用YOLOv5时需要)
try:
    from yolocode.yolov5.utils import TryExcept
    from yolocode.yolov5.utils.general import (
        LOGGER,
        Profile,
        colorstr,
        increment_path,
        is_jupyter,
        make_divisible,
        non_max_suppression,
        scale_boxes,
        xyxy2xywh,
    )
    from yolocode.yolov5.utils.dataloaders import exif_transpose, letterbox
    from yolocode.yolov5.utils.torch_utils import copy_attr, smart_inference_mode
    from yolocode.yolov8.utils.plotting import Annotator, colors, save_one_box

    YOLOV5_AVAILABLE = True
except ImportError as exc:
    _YOLOV5_IMPORT_ERROR = exc
    # YOLOv5依赖不可用,类定义仍然可以导入但不能实例化
    YOLOV5_AVAILABLE = False

    # 提供占位符
    def TryExcept(msg):
        """Return a no-op decorator when YOLOv5 helpers are unavailable."""

        def decorator(func):
            return func

        return decorator

    LOGGER = None
    Profile = None
    colorstr = None
    increment_path = None
    is_jupyter = None
    make_divisible = None
    non_max_suppression = None
    scale_boxes = None
    xyxy2xywh = None
    exif_transpose = None
    letterbox = None
    copy_attr = None

    def smart_inference_mode():
        """Return a no-op inference decorator when YOLOv5 is unavailable."""

        def decorator(func):
            return func

        return decorator

    Annotator = None
    colors = None
    save_one_box = None


# 导入DetectMultiBackend
# IPython 是可选的,仅在 Jupyter 环境中需要
try:
    from IPython.display import display

    IPYTHON_AVAILABLE = True
except ImportError:
    IPYTHON_AVAILABLE = False

    def display(*args, **kwargs):
        return None


def _require_yolov5_runtime() -> None:
    if YOLOV5_AVAILABLE:
        return
    detail = str(_YOLOV5_IMPORT_ERROR or "YOLOv5 helper modules were not found")
    raise RuntimeError(
        "Legacy YOLOv5 Python helpers are unavailable. Configure or install the "
        "supported runtime through 'legacy_runtime.yolov5.root' and use the "
        f"legacy runtime bridge. Original import error: {detail}"
    ) from _YOLOV5_IMPORT_ERROR


def _remote_image_timeout_sec() -> float:
    from yolov8.core.setup import get_config

    value = get_config().get("prediction.remote_image_timeout_sec")
    if isinstance(value, bool):
        raise ValueError("prediction.remote_image_timeout_sec must be a positive number")
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "prediction.remote_image_timeout_sec must be a positive number"
        ) from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("prediction.remote_image_timeout_sec must be a positive number")
    return timeout


def _load_image_source(source: str | Path) -> Image.Image:
    source_text = str(source)
    if source_text.startswith(("http://", "https://")):
        with requests.get(
            source_text,
            stream=True,
            timeout=_remote_image_timeout_sec(),
        ) as response:
            response.raise_for_status()
            with Image.open(response.raw) as image:
                return ImageOps.exif_transpose(image).copy()

    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).copy()


class AutoShape(nn.Module):
    """
    YOLOv5 input-robust model wrapper for passing cv2/np/PIL/torch inputs

    包含预处理、推理和NMS后处理的完整流程

    Attributes:
        conf (float): NMS置信度阈值
        iou (float): NMS IoU阈值
        agnostic (bool): NMS是否类别无关
        multi_label (bool): NMS是否支持多标签
        classes (list): 过滤的类别列表
        max_det (int): 每张图像的最大检测数
        amp (bool): 是否使用自动混合精度推理
    """

    conf = 0.25  # NMS confidence threshold
    iou = 0.45  # NMS IoU threshold
    agnostic = False  # NMS class-agnostic
    multi_label = False  # NMS multiple labels per box
    classes = None  # (optional list) filter by class, i.e. = [0, 15, 16] for COCO persons, cats and dogs
    max_det = 1000  # maximum number of detections per image
    amp = False  # Automatic Mixed Precision (AMP) inference

    def __init__(self, model, verbose=True):
        """
        初始化AutoShape包装器

        Args:
            model: YOLOv5模型或DetectMultiBackend实例
            verbose: 是否打印信息
        """
        super().__init__()
        _require_yolov5_runtime()
        if verbose:
            LOGGER.info("Adding AutoShape... ")
        copy_attr(
            self,
            model,
            include=("yaml", "nc", "hyp", "names", "stride", "abc"),
            exclude=(),
        )  # copy attributes
        self.dmb = isinstance(
            model, DetectMultiBackend_YOLOv5
        )  # DetectMultiBackend() instance
        self.pt = not self.dmb or model.pt  # PyTorch model
        self.model = model.eval()
        if self.pt:
            m = (
                self.model.model.model[-1] if self.dmb else self.model.model[-1]
            )  # Detect()
            m.inplace = False  # Detect.inplace=False for safe multithread inference
            m.export = True  # do not output loss values

    def _apply(self, fn):
        """
        Apply to(), cpu(), cuda(), half() to model tensors that are not parameters or registered buffers

        Args:
            fn: 应用的函数

        Returns:
            self
        """
        super()._apply(fn)
        if self.pt:
            m = (
                self.model.model.model[-1] if self.dmb else self.model.model[-1]
            )  # Detect()
            m.stride = fn(m.stride)
            m.grid = list(map(fn, m.grid))
            if isinstance(m.anchor_grid, list):
                m.anchor_grid = list(map(fn, m.anchor_grid))
        return self

    @smart_inference_mode()
    def forward(self, ims, size=640, augment=False, profile=False):
        """
        Inference from various sources

        支持的输入格式:
            file:     ims = 'data/images/zidane.jpg'  # str or PosixPath
            URI:          = 'https://ultralytics.com/images/zidane.jpg'
            OpenCV:       = cv2.imread('image.jpg')[:,:,::-1]  # HWC BGR to RGB x(640,1280,3)
            PIL:          = Image.open('image.jpg') or ImageGrab.grab()  # HWC x(640,1280,3)
            numpy:        = np.zeros((640,1280,3))  # HWC
            torch:        = torch.zeros(16,3,320,640)  # BCHW (scaled to size=640, 0-1 values)
            multiple:     = [Image.open('image1.jpg'), Image.open('image2.jpg'), ...]  # list of images

        Args:
            ims: 输入图像(多种格式)
            size: 推理尺寸 (height, width)
            augment: 是否使用测试时增强
            profile: 是否进行性能分析

        Returns:
            Detections: 检测结果对象
        """
        dt = (Profile(), Profile(), Profile())
        with dt[0]:
            if isinstance(size, int):  # expand
                size = (size, size)
            p = (
                next(self.model.parameters())
                if self.pt
                else torch.empty(1, device=self.model.device)
            )  # param
            autocast = self.amp and (
                p.device.type != "cpu"
            )  # Automatic Mixed Precision (AMP) inference
            if isinstance(ims, torch.Tensor):  # torch
                with amp.autocast(autocast):
                    return self.model(
                        ims.to(p.device).type_as(p), augment=augment
                    )  # inference

            # Pre-process
            n, ims = (
                (len(ims), list(ims)) if isinstance(ims, (list, tuple)) else (1, [ims])
            )  # number, list of images
            shape0, shape1, files = [], [], []  # image and inference shapes, filenames
            for i, source_image in enumerate(ims):
                image = source_image
                f = f"image{i}"  # filename
                if isinstance(image, (str, Path)):  # filename or uri
                    image, f = _load_image_source(image), image
                    image = np.asarray(image)
                elif isinstance(image, Image.Image):  # PIL Image
                    image, f = (
                        np.asarray(exif_transpose(image)),
                        getattr(source_image, "filename", f) or f,
                    )
                files.append(Path(f).with_suffix(".jpg").name)
                if image.shape[0] < 5:  # image in CHW
                    image = image.transpose(
                        (1, 2, 0)
                    )  # reverse dataloader .transpose(2, 0, 1)
                image = (
                    image[..., :3]
                    if image.ndim == 3
                    else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                )  # enforce 3ch input
                s = image.shape[:2]  # HWC
                shape0.append(s)  # image shape
                g = max(size) / max(s)  # gain
                shape1.append([int(y * g) for y in s])
                ims[i] = (
                    image if image.data.contiguous else np.ascontiguousarray(image)
                )  # update
            shape1 = [
                make_divisible(x, self.stride) for x in np.array(shape1).max(0)
            ]  # inf shape
            x = [letterbox(im, shape1, auto=False)[0] for im in ims]  # pad
            x = np.ascontiguousarray(
                np.array(x).transpose((0, 3, 1, 2))
            )  # stack and BHWC to BCHW
            x = torch.from_numpy(x).to(p.device).type_as(p) / 255  # uint8 to fp16/32

        with amp.autocast(autocast):
            # Inference
            with dt[1]:
                y = self.model(x, augment=augment)  # forward

            # Post-process
            with dt[2]:
                y = non_max_suppression(
                    y if self.dmb else y[0],
                    self.conf,
                    self.iou,
                    self.classes,
                    self.agnostic,
                    self.multi_label,
                    max_det=self.max_det,
                )  # NMS
                for i in range(n):
                    scale_boxes(shape1, y[i][:, :4], shape0[i])

            return Detections(ims, y, files, dt, self.names, x.shape)


class Detections:
    """
    YOLOv5 detections class for inference results

    提供多种格式的检测结果输出和可视化功能
    """

    def __init__(self, ims, pred, files, times=(0, 0, 0), names=None, shape=None):
        """
        初始化检测结果

        Args:
            ims: 输入图像列表
            pred: 预测结果列表 (xyxy, conf, cls)
            files: 文件名列表
            times: 性能分析时间 (预处理, 推理, NMS)
            names: 类别名称字典
            shape: 推理形状 (BCHW)
        """
        _require_yolov5_runtime()
        super().__init__()
        d = pred[0].device  # device
        gn = [
            torch.tensor([*(im.shape[i] for i in [1, 0, 1, 0]), 1, 1], device=d)
            for im in ims
        ]  # normalizations
        self.ims = ims  # list of images as numpy arrays
        self.pred = pred  # list of tensors pred[0] = (xyxy, conf, cls)
        self.names = names  # class names
        self.files = files  # image filenames
        self.times = times  # profiling times
        self.xyxy = pred  # xyxy pixels
        self.xywh = [xyxy2xywh(x) for x in pred]  # xywh pixels
        self.xyxyn = [x / g for x, g in zip(self.xyxy, gn, strict=True)]  # xyxy normalized
        self.xywhn = [x / g for x, g in zip(self.xywh, gn, strict=True)]  # xywh normalized
        self.n = len(self.pred)  # number of images (batch size)
        self.t = tuple(x.t / self.n * 1e3 for x in times)  # timestamps (ms)
        self.s = tuple(shape)  # inference BCHW shape

    def _run(
        self,
        pprint=False,
        show=False,
        save=False,
        crop=False,
        render=False,
        labels=True,
        save_dir=Path(""),
    ):
        """
        内部运行方法,处理各种输出需求

        Args:
            pprint: 是否打印结果
            show: 是否显示图像
            save: 是否保存图像
            crop: 是否裁剪检测框
            render: 是否渲染到原图
            labels: 是否显示标签
            save_dir: 保存目录

        Returns:
            str or list: 打印字符串或裁剪结果列表
        """
        s, crops = "", []
        for i, (source_image, pred) in enumerate(zip(self.ims, self.pred, strict=True)):
            image = source_image
            s += f"\nimage {i + 1}/{len(self.pred)}: {image.shape[0]}x{image.shape[1]} "  # string
            if pred.shape[0]:
                for c in pred[:, -1].unique():
                    n = (pred[:, -1] == c).sum()  # detections per class
                    s += f"{n} {self.names[int(c)]}{'s' * (n > 1)}, "  # add to string
                s = s.rstrip(", ")
                if show or save or render or crop:
                    annotator = Annotator(image, example=str(self.names))
                    for *box, conf, cls in reversed(pred):  # xyxy, confidence, class
                        label = f"{self.names[int(cls)]} {conf:.2f}"
                        if crop:
                            file = (
                                save_dir
                                / "crops"
                                / self.names[int(cls)]
                                / self.files[i]
                                if save
                                else None
                            )
                            crops.append(
                                {
                                    "box": box,
                                    "conf": conf,
                                    "cls": cls,
                                    "label": label,
                                    "im": save_one_box(box, image, file=file, save=save),
                                }
                            )
                        else:  # all others
                            annotator.box_label(
                                box, label if labels else "", color=colors(cls)
                            )
                    image = annotator.im
            else:
                s += "(no detections)"

            image = (
                Image.fromarray(image.astype(np.uint8))
                if isinstance(image, np.ndarray)
                else image
            )  # from np
            if show:
                if is_jupyter() and IPYTHON_AVAILABLE:
                    display(image)
                else:
                    image.show(self.files[i])
            if save:
                f = self.files[i]
                image.save(save_dir / f)  # save
                if i == self.n - 1:
                    LOGGER.info(
                        f"Saved {self.n} image{'s' * (self.n > 1)} to {colorstr('bold', save_dir)}"
                    )
            if render:
                self.ims[i] = np.asarray(image)
        if pprint:
            s = s.lstrip("\n")
            return (
                f"{s}\nSpeed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {self.s}"
                % self.t
            )
        if crop:
            if save:
                LOGGER.info(f"Saved results to {save_dir}\n")
            return crops
        return None

    @TryExcept("Showing images is not supported in this environment")
    def show(self, labels=True):
        """显示检测结果"""
        self._run(show=True, labels=labels)  # show results

    def save(self, labels=True, save_dir="runs/detect/exp", exist_ok=False):
        """
        保存检测结果

        Args:
            labels: 是否显示标签
            save_dir: 保存目录
            exist_ok: 目录存在时是否覆盖
        """
        save_dir = increment_path(save_dir, exist_ok, mkdir=True)  # increment save_dir
        self._run(save=True, labels=labels, save_dir=save_dir)  # save results

    def crop(self, save=True, save_dir="runs/detect/exp", exist_ok=False):
        """
        裁剪检测框

        Args:
            save: 是否保存裁剪结果
            save_dir: 保存目录
            exist_ok: 目录存在时是否覆盖

        Returns:
            list: 裁剪结果列表
        """
        save_dir = increment_path(save_dir, exist_ok, mkdir=True) if save else None
        return self._run(crop=True, save=save, save_dir=save_dir)  # crop results

    def render(self, labels=True):
        """
        渲染检测结果到原图

        Args:
            labels: 是否显示标签

        Returns:
            list: 渲染后的图像列表
        """
        self._run(render=True, labels=labels)  # render results
        return self.ims

    def pandas(self):
        """
        返回pandas DataFrame格式的检测结果

        Returns:
            Detections: 包含DataFrame的检测结果对象
        """
        new = copy(self)  # return copy
        ca = (
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "confidence",
            "class",
            "name",
        )  # xyxy columns
        cb = (
            "xcenter",
            "ycenter",
            "width",
            "height",
            "confidence",
            "class",
            "name",
        )  # xywh columns
        for k, c in zip(
            ["xyxy", "xyxyn", "xywh", "xywhn"],
            [ca, ca, cb, cb],
            strict=True,
        ):
            a = [
                [x[:5] + [int(x[5]), self.names[int(x[5])]] for x in x.tolist()]
                for x in getattr(self, k)
            ]  # update
            setattr(new, k, [pd.DataFrame(x, columns=c) for x in a])
        return new

    def tolist(self):
        """
        返回Detections对象列表

        Returns:
            list: Detections对象列表,每个对象对应一张图像
        """
        r = range(self.n)  # iterable
        return [
            Detections(
                [self.ims[i]],
                [self.pred[i]],
                [self.files[i]],
                self.times,
                self.names,
                self.s,
            )
            for i in r
        ]

    def print(self):
        """打印检测结果"""
        LOGGER.info(self.__str__())

    def __len__(self):
        """返回批次大小"""
        return self.n

    def __str__(self):
        """返回字符串表示"""
        return self._run(pprint=True)  # print results

    def __repr__(self):
        """返回详细字符串表示"""
        return f"YOLOv5 {self.__class__} instance\n" + self.__str__()
