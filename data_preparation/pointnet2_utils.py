# -*-coding:utf-8 -*-
"""
Re-export pointnet2_utils for data_collect.
Requires pointnet2 to be built: pip install -e src/models_3rd/pointnet2
"""
import sys
import os

# Ensure project root is in path (parent of data_preparation)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.models_3rd.pointnet2.pointnet2_utils import furthest_point_sample

__all__ = ['furthest_point_sample']
