# -*-coding:utf-8 -*-
"""
# File       : fdi_utils.py
# Time       : 2024/9/13 10:52
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import numpy as np


def fdi_to_continuous(labels):
    l = np.copy(labels)
    l[l > 0] = (l[l > 0] // 10 - 1) * 8 + l[l > 0] % 10
    return l


def continuous_to_fdi(labels):
    l = np.copy(labels)
    l[l > 0] = ((l[l > 0] - 1) // 8 + 1) * 10 + (l[l > 0] - 1) % 8 + 1
    return l
