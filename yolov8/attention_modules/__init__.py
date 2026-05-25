#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力机制模块统一入口

- 所有注意力机制实现存放在本目录下，每种机制一个文件：
  - attention_se.py         (SE: Squeeze-and-Excitation)
  - attention_cbam.py       (CBAM: Convolutional Block Attention Module)
  - attention_ca.py         (CA: Coordinate Attention)
  - attention_eca.py        (ECA: Efficient Channel Attention)
  - attention_simam.py      (SimAM: Simple Attention Module)
  - attention_ema.py        (EMA: Efficient Multi-scale Attention)
  - attention_gam.py        (GAM: Global Attention Mechanism)
  - attention_bam.py        (BAM: Bottleneck Attention Module)
  - attention_triplet.py    (Triplet Attention)
  - attention_nam.py        (NAM: Normalization-based Attention Module)
  - attention_shuffle.py   (Shuffle Attention)
  - attention_psa.py        (PSA: Polarized Self-Attention)
  - attention_sknet.py     (SKNet: Selective Kernel Networks)
  - attention_fcanet.py     (FcaNet: Frequency Channel Attention)
  - attention_nonlocal.py  (Non-local Neural Networks)
  - attention_crisscross.py (Criss-Cross Attention)
- 通过 `manager.apply_attention_from_config` 根据配置/命令行选择性启用。
"""

from . import manager

__all__ = ["manager"]

