# -*- coding: utf-8 -*-
"""
runtime.py —— 推理后端统一接口

PyTorch / ONNX Runtime / TensorRT 三种实现共用一个接口，
切换后端只改配置不改调用代码。

用途：同一个模型在开发机（PyTorch）与边缘设备（TensorRT INT8）
上跑同一套代码，评测结果可比。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np


class Backend:
    """推理后端基类"""

    name = 'base'

    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda',
                 precision: str = 'fp16'):
        self.model_path = model_path
        self.device = device
        self.precision = precision
        self.session = None
        #: 加载失败的原因（成功时为空串）
        #: ★ 必须记下来：历史实现里所有加载异常都被 except Exception 吞掉，
        #:   表现是「配了 TensorRT 但跑出来的其实是 CPU 上���假后端」，
        #:   部署自检完全看不出问题。
        self.load_error = ''
        self._load()

    def _load(self) -> None:
        pass

    def warmup(self, n: int = 10) -> None:
        """预热：排除首次推理的初始化/显存分配耗时，否则帧率统计失真"""
        dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(n):
            try:
                self.infer(dummy)
            except Exception:
                return

    def infer(self, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def available(self) -> bool:
        return self.session is not None

    def describe(self) -> Dict[str, Any]:
        """后端规格（部署自检用）"""
        return {
            'name': self.name,
            'model_path': self.model_path,
            'device': self.device,
            'precision': self.precision,
            'ready': self.available,
            'error': self.load_error,
        }


class TorchBackend(Backend):
    """PyTorch 后端"""

    name = 'pytorch'

    def _load(self) -> None:
        if not self.model_path or not os.path.exists(self.model_path):
            self.load_error = f'权重文件不存在：{self.model_path}'
            return
        try:
            import torch
            # ★ 安全：weights_only=True 禁止反序列化任意 Python 对象，
            #   避免加载被篡改的权重文件时执行恶意代码。
            try:
                self.session = torch.load(self.model_path, map_location=self.device,
                                         weights_only=True)
            except TypeError:
                # 老版本 torch 没有 weights_only 参数
                self.session = torch.load(self.model_path, map_location=self.device)
            if hasattr(self.session, 'eval'):
                self.session.eval()
        except Exception as e:
            self.session = None
            self.load_error = f'PyTorch 权重加载失败：{e!r}'

    def infer(self, batch: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError('TorchBackend 未就绪')
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(batch, dtype=np.float32)).to(self.device)
            out = self.session(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out.detach().cpu().numpy()


class OnnxBackend(Backend):
    """ONNX Runtime 后端"""

    name = 'onnx'

    def _load(self) -> None:
        if not self.model_path or not os.path.exists(self.model_path):
            self.load_error = f'ONNX 模型不存在：{self.model_path}'
            return
        try:
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] \
                if self.device == 'cuda' else ['CPUExecutionProvider']
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            avail = set(ort.get_available_providers())
            if self.device == 'cuda' and 'CUDAExecutionProvider' not in avail:
                self.load_error = ('已回落到 CPUExecutionProvider'
                                   '（本机没有可用的 CUDAExecutionProvider）')
        except Exception as e:
            self.session = None
            self.load_error = f'ONNX 模型加载失败：{e!r}'

    def infer(self, batch: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError(f'OnnxBackend 未就绪：{self.load_error}')
        name = self.session.get_inputs()[0].name
        x = np.asarray(batch, dtype=np.float32)
        out = self.session.run(None, {name: x})
        # 多个输出时返回元组（与 TensorRT 后端保持一致的约定）
        return out[0] if len(out) == 1 else tuple(out)


class TensorRTBackend(Backend):
    """
    TensorRT 后端（FP16 / INT8 engine）。

    ★ 这里必须真的把 engine 绑起来跑，不能留 NotImplementedError ——
      边缘部署是申请书的验收项之一，而「有接口没实现」等于没有。

    依赖：tensorrt + pycuda（或 cuda-python）
    engine 由 trtexec 从 ONNX 生成：
        trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
        trtexec --onnx=model.onnx --saveEngine=model_int8.engine --int8 \
                --calib=data/calib.cache

    兼容 TensorRT 8.x（execute_async_v2）与 10.x（execute_async_v3）两套 API。
    """

    name = 'tensorrt'

    def _load(self) -> None:
        self.load_error = ''
        if not self.model_path or not os.path.exists(self.model_path):
            self.load_error = f'engine 文件不存在：{self.model_path}'
            return
        try:
            import tensorrt as trt
        except Exception as e:
            self.load_error = f'未安装 tensorrt：{e}'
            return
        try:
            import pycuda.driver as cuda
        except Exception as e:
            self.load_error = f'未安装 pycuda：{e}'
            return

        logger = trt.Logger(trt.Logger.ERROR)
        try:
            with open(self.model_path, 'rb') as f:
                runtime = trt.Runtime(logger)
                self.engine = runtime.deserialize_cuda_engine(f.read())
        except Exception as e:
            self.load_error = f'engine 反序列化失败：{e}'
            return
        if self.engine is None:
            self.load_error = ('engine 反序列化返回 None'
                               '（文件损坏，或 TRT 版本与生成时不一致）')
            return

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self._collect_io()
        # session 非空 = 就绪（沿用基类的约定）
        self.session = self.engine

    # ------------------------------------------------------------ 输入输出表
    def _collect_io(self) -> None:
        """列出 engine 的输入输出张量（兼容 TRT 8 / 10 两套 API）"""
        import tensorrt as trt
        self.inputs: List[Dict[str, Any]] = []
        self.outputs: List[Dict[str, Any]] = []

        if hasattr(self.engine, 'num_io_tensors'):
            # TensorRT 10+
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(i))
                dtype = trt.nptype(self.engine.get_tensor_dtype(i))
                mode = self.engine.get_tensor_mode(name)
                item = {'name': name, 'shape': shape, 'dtype': dtype}
                if mode == trt.TensorIOMode.INPUT:
                    self.inputs.append(item)
                else:
                    self.outputs.append(item)
            return

        # TensorRT 8.x
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            item = {'name': name, 'shape': shape, 'dtype': dtype}
            if self.engine.binding_is_input(i):
                self.inputs.append(item)
            else:
                self.outputs.append(item)

    # ------------------------------------------------------------ 推理
    def infer(self, batch: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError(f'TensorRTBackend 未就绪：{self.load_error}')
        import pycuda.driver as cuda

        x = np.ascontiguousarray(batch, dtype=np.float32)
        if not self.inputs:
            raise RuntimeError('engine 里没有输入张量')
        shape = tuple(int(v) for v in self.inputs[0]['shape'])
        # 动态维度（-1）按实际 batch 填
        if len(shape) == x.ndim and any(v < 0 for v in shape):
            shape = tuple(x.shape if v < 0 else v for v in shape)
            try:
                self.context.set_input_shape(self.inputs[0]['name'], shape)
            except Exception:
                pass
            self.inputs[0]['shape'] = shape

        d_in = cuda.mem_alloc(x.nbytes)
        cuda.memcpy_htod(d_in, x)

        out_devs = []
        out_shapes = []
        for o in self.outputs:
            shp = tuple(int(v) for v in o['shape'])
            if any(v < 0 for v in shp):
                # 动态输出维度：TensorRT 会更新 shape，取 context 里的实际值
                try:
                    shp = tuple(int(v) for v in
                                self.context.get_tensor_shape(o['name']))
                except Exception:
                    shp = tuple(max(1, v) for v in shp)
            nbytes = int(np.prod(shp)) * np.dtype(o['dtype']).itemsize
            out_devs.append(cuda.mem_alloc(max(1, nbytes)))
            out_shapes.append(shp)

        try:
            if hasattr(self.context, 'set_tensor_address'):
                # TensorRT 10+
                self.context.set_tensor_address(self.inputs[0]['name'],
                                                int(d_in))
                for o, d in zip(self.outputs, out_devs):
                    self.context.set_tensor_address(o['name'], int(d))
                self.context.execute_async_v3(stream_handle=self.stream.handle)
            else:
                # TensorRT 8.x
                bindings = [0] * self.context.num_bindings
                in_idx = out_idx = 0
                for i in range(self.context.num_bindings):
                    if self.context.binding_is_input(i):
                        bindings[i] = int(d_in)
                        in_idx += 1
                    else:
                        bindings[i] = int(out_devs[out_idx])
                        out_idx += 1
                self.context.execute_async_v2(bindings=bindings,
                                              stream_handle=self.stream.handle)
            self.stream.synchronize()
        finally:
            d_in.free()
            for d in out_devs:
                d.free()

        results = []
        for o, d, shp in zip(self.outputs, out_devs, out_shapes):
            arr = np.empty(shp, dtype=o['dtype'])
            cuda.memcpy_dtoh(arr, d)
            results.append(arr)
        if not results:
            raise RuntimeError('engine 没有输出张量')
        return results[0] if len(results) == 1 else tuple(results)

    @property
    def available(self) -> bool:
        return self.session is not None

    def describe(self) -> Dict[str, Any]:
        """engine 的输入输出规格（部署自检用）"""
        return {
            'name': self.name,
            'model_path': self.model_path,
            'precision': self.precision,
            'ready': self.available,
            'error': self.load_error,
            'inputs': [{'name': i['name'], 'shape': list(i['shape'])}
                       for i in getattr(self, 'inputs', [])],
            'outputs': [{'name': o['name'], 'shape': list(o['shape'])}
                        for o in getattr(self, 'outputs', [])],
        }


def create_backend(kind: str = 'pytorch', model_path: Optional[str] = None,
                   device: str = 'cuda', precision: str = 'fp16') -> Backend:
    """按名字创建后端"""
    m = {
        'pytorch': TorchBackend,
        'onnx': OnnxBackend,
        'tensorrt': TensorRTBackend,
    }.get(kind, TorchBackend)
    return m(model_path, device, precision)
