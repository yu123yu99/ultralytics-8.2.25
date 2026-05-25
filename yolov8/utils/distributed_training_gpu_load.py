from __future__ import annotations

from typing import List


class DistributedTrainingGpuLoadMixin:
    def get_gpu_utilization(self, gpu_id: int) -> float:
        """
        获取GPU利用率

        Args:
            gpu_id: GPU ID

        Returns:
            利用率 (0.0-1.0)
        """
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return util.gpu / 100.0
        except Exception:
            # 如果无法获取，返回0.5（中等负载）
            return 0.5

    def update_gpu_loads(self):
        """
        ✅ 核心功能增强：更新GPU负载（智能负载均衡）
        """
        available_gpus = self.detect_available_gpus()
        for gpu_id in available_gpus:
            utilization = self.get_gpu_utilization(gpu_id)
            self.gpu_loads[gpu_id] = utilization

            if gpu_id not in self.gpu_utilization_history:
                self.gpu_utilization_history[gpu_id] = []
            self.gpu_utilization_history[gpu_id].append(utilization)

            # 只保留最近100条记录
            if len(self.gpu_utilization_history[gpu_id]) > 100:
                self.gpu_utilization_history[gpu_id] = self.gpu_utilization_history[gpu_id][-100:]

    def get_least_loaded_gpus(self, num_gpus: int) -> List[int]:
        """
        获取负载最低的GPU列表

        Args:
            num_gpus: 需要的GPU数量

        Returns:
            GPU ID列表
        """
        self.update_gpu_loads()
        available_gpus = self.detect_available_gpus()

        if len(available_gpus) < num_gpus:
            return available_gpus

        # 按负载排序
        sorted_gpus = sorted(available_gpus, key=lambda gpu_id: self.gpu_loads.get(gpu_id, 0.5))

        return sorted_gpus[:num_gpus]



__all__ = ["DistributedTrainingGpuLoadMixin"]
