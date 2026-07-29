# -*- coding: utf-8 -*-
"""
OPC-UA 工业双向握手与状态机管理器
职责：
  - 处理 PLC 触发信号 (Trigger) 与 AI 完成信号 (Done) 之间的双向握手协议
  - 避免网络/进程假死，状态自愈，确保工件定位与视觉检测的严密同步
"""
import logging
import threading
from typing import Callable, Optional, Any
from yolov8.core.protocols.opcua_client import OPCUAClient

logger = logging.getLogger(__name__)


class OPCUAHandshakeManager:
    """OPC-UA 工业双向握手管理器"""

    def __init__(
        self,
        cfg: Any,
        trigger_callback: Callable[[], Any]
    ) -> None:
        """
        初始化握手管理器

        Args:
            cfg: 全局配置对象
            trigger_callback: 触发时的检测回调函数，需返回用于写入 result_node 的最终值
        """
        self.cfg = cfg
        self.trigger_callback = trigger_callback

        # 读取配置，杜绝硬编码
        self.enabled = False
        self.trigger_node = "ns=2;s=Handshake_Trigger"
        self.done_node = "ns=2;s=Handshake_Done"
        self.result_node = "ns=2;s=Handshake_Result"

        self._load_config()

        self._client: Optional[OPCUAClient] = None
        self._state = "IDLE"  # IDLE, PROCESSING, DONE
        self._lock = threading.Lock()

    def _load_config(self) -> None:
        if self.cfg is None:
            return
        try:
            # 兼容点号路径或对象获取
            def _get(key, default):
                try:
                    return self.cfg.get(key, default)
                except Exception:
                    return default

            self.enabled = bool(_get("opcua.handshake.enabled", False))
            self.trigger_node = str(_get("opcua.handshake.trigger_node", "ns=2;s=Handshake_Trigger"))
            self.done_node = str(_get("opcua.handshake.done_node", "ns=2;s=Handshake_Done"))
            self.result_node = str(_get("opcua.handshake.result_node", "ns=2;s=Handshake_Result"))
        except Exception as e:
            logger.warning(f"[Handshake] 读取握手配置失败，使用默认值: {e}")

    def start(self) -> bool:
        """启动握手监听"""
        if not self.enabled:
            logger.info("[Handshake] 双向握手功能未启用")
            return False

        try:
            self._client = OPCUAClient.instance(cfg=self.cfg)
            # 确保客户端已连接
            if not self._client.is_connected():
                self._client.connect(block=False)

            # 订阅触发节点
            success = self._client.subscribe(
                self.trigger_node,
                callback=self._on_trigger_changed,
                period_ms=200
            )

            if success:
                logger.info(f"[Handshake] 双向握手监听启动成功 | 订阅节点: {self.trigger_node}")
                # 启动时确保 Done 处于复位状态
                self._client.write_node(self.done_node, False, sync=True)
                return True
            else:
                logger.warning("[Handshake] 订阅触发节点失败，等待自愈重连")
                return False
        except Exception as e:
            logger.error(f"[Handshake] 启动失败: {e}", exc_info=True)
            return False

    def stop(self) -> None:
        """停止握手监听"""
        if self._client:
            try:
                self._client.unsubscribe(self.trigger_node)
            except Exception as exc:
                logger.warning("[Handshake] Failed to unsubscribe trigger node: %s", exc)
            try:
                self._client.write_node(self.done_node, False, sync=True)
            except Exception as exc:
                logger.error("[Handshake] Failed to reset Done node while stopping: %s", exc)
        self._state = "IDLE"
        logger.info("[Handshake] 双向握手监听已停止")

    def _on_trigger_changed(self, value: Any) -> None:
        """
        处理 PLC 触发信号变更
        """
        # 对数值型(1/0)或布尔型(True/False)进行规整
        is_trigger_active = bool(value) if value is not None else False

        with self._lock:
            logger.debug(f"[Handshake] 状态机当前状态: {self._state} | 收到 Trigger 值: {is_trigger_active}")

            if is_trigger_active:
                if self._state == "IDLE":
                    # 1. 触发动作，进入 PROCESSING 状态
                    self._state = "PROCESSING"
                    logger.info("[Handshake] 检测到 Trigger 信号上升沿，启动 AI 级联推理流程...")

                    # 异步执行触发回调，防止阻塞 OPC-UA 订阅接收线程
                    threading.Thread(
                        target=self._execute_inference_flow,
                        name="OPCUAHandshakeInference",
                        daemon=True
                    ).start()
            else:
                # 2. 复位动作，当 Trigger 下降沿到来且当前处于 DONE 状态时，AI 系统复位 Done 信号
                if self._state == "DONE":
                    logger.info("[Handshake] 检测到 Trigger 信号下降沿，AI 退出完成状态，Done 信号复位")
                    try:
                        self._client.write_node(self.done_node, False)
                    except Exception as e:
                        logger.error(f"[Handshake] 复位 Done 节点失败: {e}")
                    self._state = "IDLE"
                elif self._state == "PROCESSING":
                    # 容灾：如果在处理中触发突然断开，允许重置为 IDLE
                    logger.warning("[Handshake] 处于 PROCESSING 中发现 Trigger 提前撤回，异常重置为 IDLE")
                    self._state = "IDLE"

    def _execute_inference_flow(self) -> None:
        """核心推理与写入状态机转换循环"""
        try:
            # 执行外部注入的捕获与推理回调
            result_val = self.trigger_callback()

            with self._lock:
                if self._state != "PROCESSING":
                    logger.warning(f"[Handshake] 推理完成但状态已发生改变 ({self._state})，放弃本周期")
                    return

                # 2. 推送检测结果并拉高 Done
                logger.info(f"[Handshake] 推理成功完成。写入结果: {result_val} 到 {self.result_node}")
                self._client.write_node(self.result_node, result_val, sync=True)

                logger.info(f"[Handshake] 推起 AI 完成信号 ({self.done_node} = True)")
                self._client.write_node(self.done_node, True, sync=True)

                self._state = "DONE"
        except Exception as e:
            logger.error(f"[Handshake] 推理及通信流发生崩溃: {e}", exc_info=True)
            with self._lock:
                # 发生异常时，安全退回到 IDLE
                self._state = "IDLE"
                try:
                    self._client.write_node(self.done_node, False, sync=True)
                except Exception as reset_exc:
                    logger.error("[Handshake] Failed to reset Done node after error: %s", reset_exc)
