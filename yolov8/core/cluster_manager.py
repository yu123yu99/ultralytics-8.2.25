import logging

class ClusterManager:
    """
    轻量化的集群通信管理器 (故障恢复替代版)
    用于管理多台推理计算节点的数据分发与汇总
    """
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.is_running = False
        self.nodes = {}
        
    def start(self):
        self.is_running = True
        self.logger.info("集群管理器已启动 (基础模式)")
        
    def stop(self):
        self.is_running = False
        self.logger.info("集群管理器已停止")

# 提供一个全局的单例，给 main_window 作为服务导出
cluster_manager = ClusterManager()
