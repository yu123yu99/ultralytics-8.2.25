#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能优化系统
Performance Optimization System

功能:
- VBO/VAO管理
- 实例化渲染
- LOD系统
- 批处理
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

# 延迟导入OpenGL
try:
    from OpenGL.GL import (
        GL_STATIC_DRAW,
        GL_ARRAY_BUFFER,
        glGenBuffers,
        glBindBuffer,
        glBufferData,
        glGenVertexArrays,
        glBindVertexArray,
        glDeleteBuffers,
        glDeleteVertexArrays,
    )
    from OpenGL.arrays import vbo

    OpenGL_available = True
except ImportError:
    OpenGL_available = False
    GL_ARRAY_BUFFER = 0
    GL_STATIC_DRAW = 0

    def glGenBuffers(_count):
        return 0

    def glBindBuffer(*_args, **_kwargs):
        return None

    def glBufferData(*_args, **_kwargs):
        return None

    def glGenVertexArrays(_count):
        return 0

    def glBindVertexArray(*_args, **_kwargs):
        return None

    def glDeleteBuffers(*_args, **_kwargs):
        return None

    def glDeleteVertexArrays(*_args, **_kwargs):
        return None


@dataclass
class MeshData:
    """网格数据"""

    vertices: np.ndarray
    normals: np.ndarray = None
    colors: np.ndarray = None
    indices: np.ndarray = None


class VBOManager:
    """VBO管理器"""

    def __init__(self):
        """初始化VBO管理器"""
        self.vbos: Dict[str, int] = {}
        self.vaos: Dict[str, int] = {}

    def create_vbo(self, name: str, data: np.ndarray, usage=GL_STATIC_DRAW) -> int:
        """
        创建VBO

        Args:
            name: VBO名称
            data: 数据
            usage: 使用方式

        Returns:
            VBO ID
        """
        if not OpenGL_available:
            return 0

        vbo_id = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo_id)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, usage)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        self.vbos[name] = vbo_id
        return vbo_id

    def create_vao(self, name: str) -> int:
        """
        创建VAO

        Args:
            name: VAO名称

        Returns:
            VAO ID
        """
        if not OpenGL_available:
            return 0

        vao_id = glGenVertexArrays(1)
        self.vaos[name] = vao_id
        return vao_id

    def bind_vao(self, name: str):
        """绑定VAO"""
        if not OpenGL_available or name not in self.vaos:
            return
        glBindVertexArray(self.vaos[name])

    def unbind_vao(self):
        """解绑VAO"""
        if not OpenGL_available:
            return
        glBindVertexArray(0)

    def delete_vbo(self, name: str):
        """删除VBO"""
        if not OpenGL_available or name not in self.vbos:
            return
        glDeleteBuffers(1, [self.vbos[name]])
        del self.vbos[name]

    def delete_vao(self, name: str):
        """删除VAO"""
        if not OpenGL_available or name not in self.vaos:
            return
        glDeleteVertexArrays(1, [self.vaos[name]])
        del self.vaos[name]

    def cleanup(self):
        """清理所有VBO/VAO"""
        if not OpenGL_available:
            return

        for vbo_id in self.vbos.values():
            glDeleteBuffers(1, [vbo_id])
        for vao_id in self.vaos.values():
            glDeleteVertexArrays(1, [vao_id])

        self.vbos.clear()
        self.vaos.clear()


class InstancedRenderer:
    """实例化渲染器"""

    def __init__(self):
        """初始化实例化渲染器"""
        self.instance_data: Dict[str, List[np.ndarray]] = {}

    def add_instance(self, mesh_name: str, transform: np.ndarray):
        """
        添加实例

        Args:
            mesh_name: 网格名称
            transform: 变换矩阵
        """
        if mesh_name not in self.instance_data:
            self.instance_data[mesh_name] = []
        self.instance_data[mesh_name].append(transform)

    def clear_instances(self, mesh_name: str = None):
        """清除实例"""
        if mesh_name is None:
            self.instance_data.clear()
        elif mesh_name in self.instance_data:
            self.instance_data[mesh_name].clear()

    def get_instance_count(self, mesh_name: str) -> int:
        """获取实例数量"""
        return len(self.instance_data.get(mesh_name, []))

    def get_instance_transforms(self, mesh_name: str) -> np.ndarray:
        """
        获取实例变换矩阵数组

        Returns:
            变换矩阵数组 (N, 4, 4)
        """
        transforms = self.instance_data.get(mesh_name, [])
        if not transforms:
            return np.array([])
        return np.array(transforms)


@dataclass
class LODLevel:
    """LOD级别"""

    distance: float  # 距离阈值
    mesh_data: MeshData
    vertex_count: int


class LODSystem:
    """LOD(细节层次)系统"""

    def __init__(self):
        """初始化LOD系统"""
        self.lod_objects: Dict[str, List[LODLevel]] = {}

    def add_lod_object(self, object_name: str, lod_levels: List[LODLevel]):
        """
        添加LOD对象

        Args:
            object_name: 对象名称
            lod_levels: LOD级别列表 (按距离从近到远排序)
        """
        # 按距离排序
        lod_levels.sort(key=lambda x: x.distance)
        self.lod_objects[object_name] = lod_levels

    def get_lod_level(self, object_name: str, distance: float) -> Optional[LODLevel]:
        """
        根据距离获取LOD级别

        Args:
            object_name: 对象名称
            distance: 距离

        Returns:
            LOD级别
        """
        if object_name not in self.lod_objects:
            return None

        lod_levels = self.lod_objects[object_name]

        # 选择合适的LOD级别
        for lod in lod_levels:
            if distance <= lod.distance:
                return lod

        # 返回最低级别
        return lod_levels[-1] if lod_levels else None

    def calculate_distance(self, object_pos: np.ndarray, camera_pos: np.ndarray) -> float:
        """计算距离"""
        return np.linalg.norm(object_pos - camera_pos)


class BatchRenderer:
    """批处理渲染器"""

    def __init__(self):
        """初始化批处理渲染器"""
        self.batches: Dict[str, List[MeshData]] = {}

    def add_to_batch(self, material_name: str, mesh: MeshData):
        """
        添加到批次

        Args:
            material_name: 材质名称
            mesh: 网格数据
        """
        if material_name not in self.batches:
            self.batches[material_name] = []
        self.batches[material_name].append(mesh)

    def merge_batch(self, material_name: str) -> Optional[MeshData]:
        """
        合并批次

        Args:
            material_name: 材质名称

        Returns:
            合并后的网格数据
        """
        if material_name not in self.batches or not self.batches[material_name]:
            return None

        meshes = self.batches[material_name]

        # 合并顶点
        all_vertices = []
        all_normals = []
        all_colors = []

        for mesh in meshes:
            all_vertices.append(mesh.vertices)
            if mesh.normals is not None:
                all_normals.append(mesh.normals)
            if mesh.colors is not None:
                all_colors.append(mesh.colors)

        merged = MeshData(
            vertices=np.vstack(all_vertices) if all_vertices else np.array([]),
            normals=np.vstack(all_normals) if all_normals else None,
            colors=np.vstack(all_colors) if all_colors else None,
        )

        return merged

    def clear_batch(self, material_name: str = None):
        """清除批次"""
        if material_name is None:
            self.batches.clear()
        elif material_name in self.batches:
            self.batches[material_name].clear()


class PerformanceOptimizer:
    """性能优化器"""

    def __init__(self):
        """初始化性能优化器"""
        self.vbo_manager = VBOManager()
        self.instanced_renderer = InstancedRenderer()
        self.lod_system = LODSystem()
        self.batch_renderer = BatchRenderer()

        # 性能统计
        self.stats = {"draw_calls": 0, "vertices_rendered": 0, "instances_rendered": 0}

    def reset_stats(self):
        """重置统计"""
        self.stats = {"draw_calls": 0, "vertices_rendered": 0, "instances_rendered": 0}

    def get_stats(self) -> Dict:
        """获取统计信息"""
        return self.stats.copy()

    def cleanup(self):
        """清理资源"""
        self.vbo_manager.cleanup()
        self.instanced_renderer.clear_instances()
        self.batch_renderer.clear_batch()
