from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class DistributedTrainingCoreMixin:
    def detect_available_gpus(self) -> List[int]:
        """
        检测可用的GPU

        Returns:
            GPU ID列表
        """
        if not torch.cuda.is_available():
            return []

        gpu_count = torch.cuda.device_count()
        available_gpus = []

        for i in range(gpu_count):
            try:
                # 检查GPU是否可用
                torch.cuda.set_device(i)
                torch.cuda.empty_cache()
                available_gpus.append(i)
            except Exception as e:
                self.logger.warning(f"GPU {i} 不可用: {e}")

        return available_gpus

    def find_free_port(self) -> int:
        """
        查找可用端口

        Returns:
            可用端口号
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            s.listen(1)
            port = s.getsockname()[1]
        return port

    def setup_distributed(
        self,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        backend: str = "nccl",
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
    ) -> bool:
        """
        设置分布式训练环境

        Args:
            rank: 进程rank（None则从环境变量读取）
            world_size: 总进程数（None则从环境变量读取）
            backend: 通信后端（'nccl' for GPU, 'gloo' for CPU）
            master_addr: 主节点地址
            master_port: 主节点端口

        Returns:
            是否成功设置
        """
        # 从环境变量读取（如果未提供）
        try:
            if rank is None:
                rank = int(os.environ.get("RANK", "-1"))
            if world_size is None:
                world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if master_addr is None:
                master_addr = os.environ.get("MASTER_ADDR", "localhost")
            if master_port is None:
                master_port = int(os.environ.get("MASTER_PORT", "29500"))
        except (TypeError, ValueError) as exc:
            self.logger.error("分布式训练环境变量无效: %s", exc)
            return False

        self.rank = rank
        self.world_size = world_size
        self.master_addr = master_addr
        self.master_port = master_port

        # 单GPU训练
        if world_size <= 1:
            self.is_distributed = False
            self.logger.info("单GPU训练模式")
            return True

        # 分布式训练设置
        if not dist.is_available():
            self.logger.error("PyTorch分布式训练不可用")
            return False

        # 初始化进程组
        try:
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=backend, init_method=f"tcp://{master_addr}:{master_port}", rank=rank, world_size=world_size
                )

            self.is_distributed = True
            self.local_rank = int(os.environ.get("LOCAL_RANK", rank))

            # 设置当前设备
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)

            self.logger.info(
                f"分布式训练已设置: rank={rank}/{world_size-1}, " f"local_rank={self.local_rank}, backend={backend}"
            )
            return True

        except Exception as e:
            self.logger.error(f"设置分布式训练失败: {e}")
            return False

    def wrap_model_with_ddp(
        self,
        model: torch.nn.Module,
        device_ids: Optional[List[int]] = None,
        find_unused_parameters: bool = False,
        **ddp_kwargs,
    ) -> torch.nn.Module:
        """
        使用DDP包装模型

        Args:
            model: PyTorch模型
            device_ids: 设备ID列表（None则使用local_rank）
            find_unused_parameters: 是否查找未使用的参数
            **ddp_kwargs: 其他DDP参数

        Returns:
            DDP包装的模型
        """
        if not self.is_distributed:
            return model

        if device_ids is None:
            device_ids = [self.local_rank] if self.local_rank >= 0 else None

        ddp_model = DDP(
            model,
            device_ids=device_ids,
            output_device=self.local_rank if self.local_rank >= 0 else None,
            find_unused_parameters=find_unused_parameters,
            **ddp_kwargs,
        )

        self.logger.info(f"模型已使用DDP包装: device_ids={device_ids}")
        return ddp_model

    def prepare_dataloader_for_ddp(self, dataloader: torch.utils.data.DataLoader) -> torch.utils.data.DataLoader:
        """
        为DDP准备数据加载器（添加DistributedSampler）

        Args:
            dataloader: 数据加载器

        Returns:
            配置好的数据加载器
        """
        if not self.is_distributed:
            return dataloader

        from torch.utils.data.distributed import DistributedSampler

        dataset = dataloader.dataset
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=dataloader.sampler is not None and hasattr(dataloader.sampler, "shuffle"),
        )

        # 创建新的DataLoader
        new_dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=dataloader.batch_size,
            sampler=sampler,
            num_workers=dataloader.num_workers,
            pin_memory=dataloader.pin_memory,
            drop_last=dataloader.drop_last,
        )

        self.logger.info("数据加载器已配置DistributedSampler")
        return new_dataloader

    def cleanup_distributed(self):
        """
        清理分布式训练环境
        """
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()
            self.is_distributed = False
            self.logger.info("分布式训练环境已清理")

    def is_main_process(self) -> bool:
        """
        判断是否为主进程

        Returns:
            是否为主进程
        """
        return self.rank <= 0

    def synchronize(self):
        """
        同步所有进程
        """
        if self.is_distributed:
            dist.barrier()

    def reduce_tensor(self, tensor: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> torch.Tensor:
        """
        在所有进程间归约张量

        Args:
            tensor: 输入张量
            op: 归约操作

        Returns:
            归约后的张量
        """
        if not self.is_distributed:
            return tensor

        output = tensor.clone()
        dist.all_reduce(output, op=op)
        return output

    def broadcast_tensor(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """
        从源进程广播张量到所有进程

        Args:
            tensor: 输入张量
            src: 源进程rank

        Returns:
            广播后的张量
        """
        if not self.is_distributed:
            return tensor

        output = tensor.clone()
        dist.broadcast(output, src=src)
        return output

    def get_world_size(self) -> int:
        """
        获取总进程数

        Returns:
            总进程数
        """
        return self.world_size

    def get_rank(self) -> int:
        """
        获取当前进程rank

        Returns:
            当前进程rank
        """
        return self.rank

    def get_local_rank(self) -> int:
        """
        获取本地rank

        Returns:
            本地rank
        """
        return self.local_rank

    def create_ddp_command(
        self, script_path: str, num_gpus: int, master_port: Optional[int] = None, **kwargs
    ) -> Tuple[List[str], Dict[str, Any]]:
        """
        创建DDP训练命令

        Args:
            script_path: 训练脚本路径
            num_gpus: GPU数量
            master_port: 主节点端口（None则自动查找）
            **kwargs: 其他参数

        Returns:
            (命令列表, 环境变量字典)
        """
        if master_port is None:
            master_port = self.find_free_port()

        # 检查PyTorch版本
        torch_version = torch.__version__
        if torch_version >= "1.9.0":
            dist_cmd = "torch.distributed.run"
        else:
            dist_cmd = "torch.distributed.launch"

        cmd = [
            sys.executable,
            "-m",
            dist_cmd,
            "--nproc_per_node",
            str(num_gpus),
            "--master_port",
            str(master_port),
            script_path,
        ]

        # 添加其他参数
        for key, value in kwargs.items():
            if value is not None:
                cmd.extend([f"--{key}", str(value)])

        env = os.environ.copy()
        env["MASTER_PORT"] = str(master_port)

        return cmd, env

    def run_distributed_training(self, script_path: str, num_gpus: int, **kwargs) -> bool:
        """
        运行分布式训练

        Args:
            script_path: 训练脚本路径
            num_gpus: GPU数量
            **kwargs: 其他训练参数

        Returns:
            是否成功
        """
        if num_gpus <= 1:
            self.logger.warning("GPU数量 <= 1，使用单GPU训练")
            return False

        available_gpus = self.detect_available_gpus()
        if len(available_gpus) < num_gpus:
            self.logger.warning(
                f"可用GPU数量 ({len(available_gpus)}) 少于请求数量 ({num_gpus})，" f"使用 {len(available_gpus)} 个GPU"
            )
            num_gpus = len(available_gpus)

        if num_gpus <= 1:
            self.logger.warning("可用GPU数量不足，无法进行分布式训练")
            return False

        try:
            cmd, env = self.create_ddp_command(script_path, num_gpus, **kwargs)

            self.logger.info(f"启动分布式训练: {' '.join(cmd)}")
            self.logger.info(f"使用 {num_gpus} 个GPU")

            subprocess.run(  # noqa: S603 - active Python and structured DDP arguments
                cmd, env=env, check=True
            )

            self._total_trainings += 1
            self._distributed_trainings += 1

            self.logger.info("分布式训练完成")
            return True

        except subprocess.CalledProcessError as e:
            self.logger.error(f"分布式训练失败: {e}")
            self.failure_count += 1

            # 记录故障
            failure_record = {
                "timestamp": time.time(),
                "error": str(e),
                "num_gpus": num_gpus,
                "failure_count": self.failure_count,
            }
            self.failure_history.append(failure_record)

            # 自动重试
            if self.auto_retry and self.failure_count < self.max_failures:
                self.logger.info(
                    f"将在{self.retry_delay}秒后自动重试 (失败次数: {self.failure_count}/{self.max_failures})"
                )
                time.sleep(self.retry_delay)
                return self.run_distributed_training(script_path, num_gpus, **kwargs)

            # 触发故障回调
            for callback in self.on_failure_callbacks:
                try:
                    callback(failure_record)
                except Exception as e:
                    self.logger.error(f"故障回调失败: {e}")

            return False
        except Exception as e:
            self.logger.error(f"分布式训练异常: {e}")
            self.failure_count += 1

            failure_record = {
                "timestamp": time.time(),
                "error": str(e),
                "num_gpus": num_gpus,
                "failure_count": self.failure_count,
            }
            self.failure_history.append(failure_record)

            return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息（增强版：添加更多统计）

        Returns:
            统计字典
        """
        stats = {
            "total_trainings": self._total_trainings,
            "distributed_trainings": self._distributed_trainings,
            "single_gpu_trainings": self._single_gpu_trainings,
            "is_distributed": self.is_distributed,
            "current_rank": self.rank,
            "current_world_size": self.world_size,
            "available_gpus": len(self.detect_available_gpus()),
            "failure_count": self.failure_count,
            "node_count": len(self.node_list) if self.node_list else 1,
            "gpu_loads": self.gpu_loads.copy() if self.gpu_loads else {},
        }
        return stats



__all__ = ["DistributedTrainingCoreMixin"]
