# -*- coding: utf-8 -*-
"""
yolov8/core/cluster_ha_manager.py — 集群高可用与自动故障漂移管理器

职责：
  - 全局任务状态跟踪：跟踪每路 RTSP 流分配的子节点 IP 映射。
  - 故障检测与秒级接管：通过 ClusterDiscoveryEngine 监控节点状态，
    若节点 OFFLINE 或连接崩溃，执行故障漂移（Failover）。
  - 负载均衡（Load Balancing）：按照 CPU、GPU 占用水位计算节点综合负载指数，
    将漂移的任务接管给负载最小的在线节点。
  - 全程自动决策记录，不带任何 GUI/Qt 依赖。
"""
import time
import logging
import math
import threading
from typing import Any, Dict, List, Optional

from yolov8.core.cluster_task_engine import ClusterMasterClient, TaskSpec
from yolov8.core.cluster_discovery_engine import ClusterDiscoveryEngine
from yolov8.utils.config import get_config_manager

logger = logging.getLogger(__name__)

class ClusterHAController:
    """
    集群高可用任务控制器。
    """
    _instance: Optional["ClusterHAController"] = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls, discovery_engine: Optional[ClusterDiscoveryEngine] = None) -> "ClusterHAController":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(discovery_engine)
            return cls._instance

    def __init__(self, discovery_engine: Optional[ClusterDiscoveryEngine] = None) -> None:
        self.config = get_config_manager()
        self.discovery = discovery_engine or ClusterDiscoveryEngine()
        
        # 任务注册表：{task_id: (spec, assigned_node_ip, is_active)}
        self._active_tasks: Dict[str, Dict[str, Any]] = {}
        self._registry_lock = threading.Lock()
        
        self._running = False
        self._daemon_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        
        # 从全局配置文件加载 HA 参数（绝不硬编码）
        self._check_interval = float(self._cfg_get("cluster.ha.check_interval_sec", 5.0))
        self._max_load_threshold = float(self._cfg_get("cluster.ha.max_load_threshold_pct", 90.0))
        self._reassign_cooldown = float(self._cfg_get("cluster.ha.reassign_cooldown_sec", 15.0))
        self._cpu_weight = float(self._cfg_get("cluster.ha.cpu_weight", 0.4))
        self._gpu_weight = float(self._cfg_get("cluster.ha.gpu_weight", 0.6))
        self._assigned_task_weight = float(self._cfg_get("cluster.ha.assigned_task_weight", 30.0))
        self._max_gpu_temp_limit = float(self._cfg_get("cluster.ha.max_gpu_temp_limit", 85.0))
        self._shutdown_timeout = float(
            self._cfg_get("cluster.ha.shutdown_timeout_sec", 3.0)
        )
        if (
            not math.isfinite(self._shutdown_timeout)
            or self._shutdown_timeout <= 0
        ):
            raise ValueError(
                "cluster.ha.shutdown_timeout_sec must be a positive number"
            )
        
        # 冷却时间追踪：{task_id: last_assign_time}
        self._task_cooldowns: Dict[str, float] = {}

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            val = self.config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def register_task(self, spec: TaskSpec) -> None:
        """注册一个集群分发任务（未指定初始节点时会自动进行负载均衡分配）。"""
        with self._registry_lock:
            if spec.task_id not in self._active_tasks:
                self._active_tasks[spec.task_id] = {
                    "spec": spec,
                    "assigned_ip": None,
                    "is_active": False,
                    "last_error": None
                }
                logger.info(f"[ClusterHA] 注册任务: {spec.task_id} (source={spec.source})")

    def deregister_task(self, task_id: str) -> None:
        """卸载任务，并停止在对应节点上的运行。"""
        with self._registry_lock:
            task = self._active_tasks.pop(task_id, None)
            if task:
                ip = task["assigned_ip"]
                if ip:
                    logger.info(f"[ClusterHA] 卸载任务并通知节点停止: task_id={task_id} IP={ip}")
                    try:
                        ClusterMasterClient.stop_task(ip)
                    except Exception as exc:
                        logger.error(
                            "[ClusterHA] Failed to stop deregistered task %s on %s: %s",
                            task_id,
                            ip,
                            exc,
                        )
                self._task_cooldowns.pop(task_id, None)

    def start(self) -> None:
        """启动高可用检测后台守护线程。"""
        with self._lifecycle_lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._daemon_thread = threading.Thread(
                target=self._ha_loop,
                name="ClusterHAController",
                daemon=True,
            )
            thread = self._daemon_thread
        thread.start()
        logger.info(f"[ClusterHA] 集群 HA 管理器已启动，检测周期={self._check_interval}s")

    def stop(self) -> bool:
        with self._lifecycle_lock:
            self._running = False
            self._stop_event.set()
            thread = self._daemon_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._shutdown_timeout)
        if thread is not None and thread.is_alive():
            logger.warning(
                "[ClusterHA] 管理线程未在 %.2f 秒内停止",
                self._shutdown_timeout,
            )
            return False
        with self._lifecycle_lock:
            if self._daemon_thread is thread:
                self._daemon_thread = None
        logger.info("[ClusterHA] 集群 HA 管理器已停止")
        return True

    def _ha_loop(self) -> None:
        while self._running:
            try:
                self._run_ha_checks()
            except Exception as e:
                logger.error(f"[ClusterHA] HA 检测循环异常: {e}", exc_info=True)
            if self._stop_event.wait(self._check_interval):
                break

    @staticmethod
    def _reassignment_reason(task: Dict[str, Any], online_ips: set[str]) -> str:
        assigned_ip = task["assigned_ip"]
        if assigned_ip is None:
            return "initial assignment"
        if assigned_ip not in online_ips:
            return f"assigned node {assigned_ip} went OFFLINE"
        if not task["is_active"]:
            return f"connection to {assigned_ip} is inactive"
        return ""

    def _run_ha_checks(self) -> None:
        nodes = self.discovery.get_nodes()
        online_ips = [n["ip"] for n in nodes.values() if n["status"] == "ONLINE"]
        online_ip_set = set(online_ips)

        with self._registry_lock:
            tasks_to_check = list(self._active_tasks.items())

        now = time.time()
        for task_id, task in tasks_to_check:
            spec = task["spec"]
            assigned_ip = task["assigned_ip"]
            reason = self._reassignment_reason(task, online_ip_set)
            if reason:
                # 双重检查锁，确保执行调度前该任务未被并发注销
                with self._registry_lock:
                    if task_id not in self._active_tasks:
                        logger.info(f"[ClusterHA] 任务 {task_id} 在重分配前已被并发注销，停止漂移调度。")
                        continue
                    current_task = self._active_tasks[task_id]
                    reason = self._reassignment_reason(current_task, online_ip_set)
                    if not reason:
                        logger.info(f"[ClusterHA] 任务 {task_id} 已在重分配前恢复，取消漂移调度。")
                        continue
                    spec = current_task["spec"]
                    assigned_ip = current_task["assigned_ip"]
                    last_change = self._task_cooldowns.get(task_id, 0.0)

                if now - last_change < self._reassign_cooldown:
                    logger.debug(f"[ClusterHA] 任务 {task_id} 触发重分配但处于冷却中，跳过")
                    continue

                logger.warning(f"[ClusterHA] 任务 {task_id} 需要重新分配！原因: {reason}")
                
                # 寻找负载最小的可用节点
                best_ip = self._find_best_node(nodes, online_ips, spec.device)
                if best_ip:
                    # 停止旧节点的任务（保底操作）
                    if assigned_ip:
                        try:
                            ClusterMasterClient.stop_task(assigned_ip)
                        except Exception as exc:
                            logger.warning(
                                "[ClusterHA] Failed to stop task %s on previous node %s before failover: %s",
                                task_id,
                                assigned_ip,
                                exc,
                            )
                    
                    # 绑定并分发到新节点
                    try:
                        # 在下发前再次确认任务仍未注销
                        with self._registry_lock:
                            if task_id not in self._active_tasks:
                                logger.info(f"[ClusterHA] 任务 {task_id} 在下发节点前已被并发注销，放弃下发。")
                                continue
                        
                        self._dispatch_task_to_node(best_ip, spec)
                        
                        # 在锁内写入并更新实际内存注册表
                        with self._registry_lock:
                            if task_id in self._active_tasks:
                                self._task_cooldowns[task_id] = now
                                self._active_tasks[task_id]["assigned_ip"] = best_ip
                                self._active_tasks[task_id]["is_active"] = True
                                logger.info(f"[ClusterHA] 任务 {task_id} 成功漂移调度至新节点: {best_ip}")
                            else:
                                logger.info(f"[ClusterHA] 任务 {task_id} 分发完成后已被并发注销，主动停止远程节点任务。")
                                try:
                                    ClusterMasterClient.stop_task(best_ip)
                                except Exception as exc:
                                    logger.error(
                                        "[ClusterHA] Failed to stop concurrently deregistered task %s on %s: %s",
                                        task_id,
                                        best_ip,
                                        exc,
                                    )
                    except Exception as dispatch_err:
                        logger.error(f"[ClusterHA] 漂移任务 {task_id} 到节点 {best_ip} 失败: {dispatch_err}")
                        with self._registry_lock:
                            if task_id in self._active_tasks:
                                self._active_tasks[task_id]["assigned_ip"] = None
                                self._active_tasks[task_id]["is_active"] = False
                                self._active_tasks[task_id]["last_error"] = str(dispatch_err)
                    
                    # 记录可信防篡改审计事件
                    try:
                        from yolov8.core.audit_logger import AuditLogger
                        AuditLogger.instance().log_ops_event("cluster_change", {
                            "event": "failover",
                            "task_id": task_id,
                            "source_ip": assigned_ip,
                            "target_ip": best_ip,
                            "reason": reason
                        })
                    except Exception as e:
                        logger.error(f"[ClusterHA] 记录集群变更审计事件失败: {e}")
                else:
                    logger.error(f"[ClusterHA] 无法为任务 {task_id} 分配节点：集群中暂无空闲可用节点！")

    def _find_best_node(self, nodes: dict, online_ips: List[str], device: str) -> Optional[str]:
        """按负载均衡原则寻找当前最空闲的健康节点。"""
        if not online_ips:
            return None
        
        best_ip: Optional[str] = None
        min_load = float("inf")

        # 统计每个在线节点已被分配的任务数量，作为软约束
        ip_task_counts: Dict[str, int] = {}
        for ip in online_ips:
            ip_task_counts[ip] = 0
        with self._registry_lock:
            for t in self._active_tasks.values():
                ip = t["assigned_ip"]
                if ip in ip_task_counts:
                    ip_task_counts[ip] += 1

        for ip in online_ips:
            # 寻找该 IP 的 NodeInfo 负载数据
            node_info = None
            for n in nodes.values():
                if n["ip"] == ip:
                    node_info = n
                    break
            
            if not node_info:
                continue

            # 计算负载得分 = CPU占成 + GPU占成 + (当前运行任务数 * 30)
            gpu_factor = node_info.get("gpu_pct", 0.0) if device != "cpu" else 0.0
            cpu_factor = node_info.get("cpu_pct", 0.0)
            
            # 如果温度过高（熔断水位），自动避开该节点
            if node_info.get("gpu_temp", 0.0) >= self._max_gpu_temp_limit:
                logger.warning(f"[ClusterHA] 节点 {node_info['hostname']} ({ip}) GPU 温度过高 ({node_info['gpu_temp']}°C)，避免分配任务")
                continue

            assigned_tasks = ip_task_counts.get(ip, 0)
            load_score = cpu_factor * self._cpu_weight + gpu_factor * self._gpu_weight + (assigned_tasks * self._assigned_task_weight)
            
            if load_score < min_load:
                min_load = load_score
                best_ip = ip

        return best_ip

    def _dispatch_task_to_node(self, ip: str, spec: TaskSpec) -> None:
        """调用底层的 MasterClient 将任务发送出去并接收结果。"""
        def _result_callback(payload: dict) -> None:
            t_type = payload.get("type")
            if t_type == "error":
                logger.error(f"[ClusterHA] 任务 {spec.task_id} 在节点 {ip} 发生运行异常: {payload.get('msg')}")
                with self._registry_lock:
                    if spec.task_id in self._active_tasks:
                        # 标记为 inactive，将在下一轮 HA 中自动触发重新漂移
                        self._active_tasks[spec.task_id]["is_active"] = False
                        self._active_tasks[spec.task_id]["last_error"] = payload.get("msg")
            else:
                # 正常的心跳结果流
                logger.debug(f"[ClusterHA] 收到节点 {ip} 回传任务 {spec.task_id} 结果, 目标数={payload.get('num_detections')}")
                # 确保当前任务连接被标记为 active
                with self._registry_lock:
                    if spec.task_id in self._active_tasks:
                        self._active_tasks[spec.task_id]["is_active"] = True

        ClusterMasterClient.send_task(
            ip=ip,
            spec=spec,
            on_result=_result_callback
        )
