from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch


class DistributedTrainingMultiNodeMixin:
    def setup_multi_node(
        self,
        node_list: List[str],
        gpus_per_node: int = 1,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
    ) -> bool:
        """
        设置多节点分布式训练

        Args:
            node_list: 节点地址列表
            gpus_per_node: 每个节点的GPU数
            master_addr: 主节点地址（None则使用node_list[0]）
            master_port: 主节点端口（None则自动查找）

        Returns:
            是否成功设置
        """
        if not node_list:
            self.logger.error("节点列表为空")
            return False

        self.node_list = node_list
        self.nodes_per_node = gpus_per_node

        if master_addr is None:
            master_addr = node_list[0]

        if master_port is None:
            master_port = self.find_free_port()

        self.master_addr = master_addr
        self.master_port = master_port

        # 计算总world_size
        total_world_size = len(node_list) * gpus_per_node

        self.logger.info(
            f"多节点设置: {len(node_list)} 个节点, "
            f"每节点 {gpus_per_node} 个GPU, "
            f"总world_size={total_world_size}, "
            f"master={master_addr}:{master_port}"
        )

        return True

    def create_multi_node_command(
        self,
        script_path: str,
        node_list: List[str],
        gpus_per_node: int = 1,
        master_port: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Tuple[List[str], Dict[str, Any]]]:
        """
        创建多节点训练命令（为每个节点生成命令）

        Args:
            script_path: 训练脚本路径
            node_list: 节点地址列表
            gpus_per_node: 每个节点的GPU数
            master_port: 主节点端口（None则自动查找）
            **kwargs: 其他训练参数

        Returns:
            字典 {node_addr: (命令列表, 环境变量字典)}
        """
        if master_port is None:
            master_port = self.find_free_port()

        master_addr = node_list[0] if node_list else "localhost"
        total_world_size = len(node_list) * gpus_per_node

        commands = {}

        for node_idx, node_addr in enumerate(node_list):
            node_start_rank = node_idx * gpus_per_node

            # 检查PyTorch版本
            torch_version = torch.__version__
            if torch_version >= "1.9.0":
                dist_cmd = "torch.distributed.run"
                cmd = [
                    sys.executable,
                    "-m",
                    dist_cmd,
                    "--nnodes",
                    str(len(node_list)),
                    "--node_rank",
                    str(node_idx),
                    "--nproc_per_node",
                    str(gpus_per_node),
                    "--master_addr",
                    master_addr,
                    "--master_port",
                    str(master_port),
                    script_path,
                ]
            else:
                dist_cmd = "torch.distributed.launch"
                cmd = [
                    sys.executable,
                    "-m",
                    dist_cmd,
                    "--nnodes",
                    str(len(node_list)),
                    "--node_rank",
                    str(node_idx),
                    "--nproc_per_node",
                    str(gpus_per_node),
                    "--master_addr",
                    master_addr,
                    "--master_port",
                    str(master_port),
                    script_path,
                ]

            # 添加其他参数
            for key, value in kwargs.items():
                if value is not None:
                    cmd.extend([f"--{key}", str(value)])

            env = os.environ.copy()
            env["MASTER_ADDR"] = master_addr
            env["MASTER_PORT"] = str(master_port)
            env["WORLD_SIZE"] = str(total_world_size)
            env["NODE_RANK"] = str(node_idx)

            commands[node_addr] = (cmd, env)

        return commands



__all__ = ["DistributedTrainingMultiNodeMixin"]
