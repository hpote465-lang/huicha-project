# -*- coding: utf-8 -*-
"""RTMW-133 → 慧察自定义 136 点的坐标映射回归测试。"""
import numpy as np

from huicha.perception.rtmw import rtmw133_to_huicha136


def fixture(score=0.9):
    kp = np.arange(133 * 2, dtype=np.float32).reshape(133, 2)
    scores = np.full(133, score, dtype=np.float32)
    bbox = np.array([10, 20, 110, 220], dtype=np.float32)
    return kp, scores, bbox


def test_segment_mapping_and_shape():
    kp, scores, bbox = fixture()
    out = rtmw133_to_huicha136(kp, scores, bbox)
    assert out.shape == (136, 3)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[:17, :2], kp[:17])
    np.testing.assert_array_equal(out[17:38, :2], kp[91:112])   # 左手 21
    np.testing.assert_array_equal(out[38:59, :2], kp[112:133])  # 右手 21
    np.testing.assert_array_equal(out[59:127, :2], kp[23:91])   # 面部 68
    np.testing.assert_array_equal(out[:127, 2], np.concatenate([
        scores[:17], scores[91:112], scores[112:133], scores[23:91]
    ]))


def test_derived_extension_points():
    kp, scores, bbox = fixture()
    out = rtmw133_to_huicha136(kp, scores, bbox)
    neck = (kp[5] + kp[6]) / 2
    hip = (kp[11] + kp[12]) / 2
    chest = (neck + hip) / 2
    np.testing.assert_allclose(out[127, :2], [kp[0, 0], bbox[1]])  # 头顶
    np.testing.assert_allclose(out[128, :2], neck)
    np.testing.assert_allclose(out[129, :2], chest)
    np.testing.assert_allclose(out[130, :2], hip)
    np.testing.assert_array_equal(out[131:133], np.zeros((2, 3)))  # 保留空位
    np.testing.assert_array_equal(out[133, :2], kp[13])
    np.testing.assert_array_equal(out[134, :2], kp[14])
    np.testing.assert_array_equal(out[135, :2], kp[0])
    assert out[127, 2] == 0.5  # 派生头顶点最多给 0.5 置信度


def test_low_confidence_midpoint_falls_back_to_nose():
    kp, scores, bbox = fixture()
    scores[5:7] = 0.1
    scores[11:13] = 0.1
    out = rtmw133_to_huicha136(kp, scores, bbox)
    np.testing.assert_array_equal(out[128, :2], kp[0])
    np.testing.assert_array_equal(out[130, :2], kp[0])
    assert out[128, 2] == scores[0]
    assert out[130, 2] == scores[0]


def test_input_is_not_mutated():
    kp, scores, bbox = fixture()
    before = kp.copy()
    rtmw133_to_huicha136(kp, scores, bbox)
    np.testing.assert_array_equal(kp, before)
