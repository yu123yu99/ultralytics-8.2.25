#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集群任务分发引擎 v1
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
主从架构（TCP JSON 协议）：
  ▸ 主机 (Master)：从仪表盘选中节点 → _MasterClient.send_task()
  ▸ 从机 (Worker)：启动后自动 listen → 收到指令后执行本地推理（ultralytics）
  ▸ 心跳 / 结果流：Worker 每秒回传检测统计 & 状态
协议格式：每条消息 = 4-byte 大端 length prefix + UTF-8 JSON payload
"""

import json
import socket
import struct
import threading
from dataclasses import dataclass, asdict
from typing import Any, Optional, Callable

from yolov8.utils.config import get_config_manager
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.security import security_layer
from yolov8.utils.cluster_security_manager import cluster_security_manager
from yolov8.utils.system.config_schema import ClusterConfig
from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)

logger = get_logger(__name__)

_CLUSTER_SCHEMA_DEFAULTS = ClusterConfig()
DEFAULT_TASK_BIND_HOST = _CLUSTER_SCHEMA_DEFAULTS.task_bind_host
DEFAULT_TASK_PORT = _CLUSTER_SCHEMA_DEFAULTS.task_port
TASK_PORT = DEFAULT_TASK_PORT


def _read_config_value(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    try:
        if hasattr(config, "get"):
            return config.get(key, default)
    except TypeError:
        return default
    except Exception as exc:
        logger.debug(f"[ClusterTask] failed to read config key {key}: {exc}", exc_info=True)
    return default


def load_cluster_task_network_config(
    config: Any = None,
    *,
    bind_host: Optional[str] = None,
    task_port: Optional[int] = None,
) -> tuple[str, int]:
    """Resolve task distribution bind host and TCP port from the unified config."""
    if config is None:
        try:
            config = get_config_manager()
        except Exception as exc:
            logger.debug(f"[ClusterTask] failed to load config manager: {exc}", exc_info=True)
            config = None

    host = bind_host
    if host in (None, ""):
        host = _read_config_value(config, "cluster.task_bind_host", None)
    if host in (None, ""):
        host = _read_config_value(config, "cluster.task_host", DEFAULT_TASK_BIND_HOST)

    port_value = task_port
    if port_value in (None, ""):
        port_value = _read_config_value(config, "cluster.task_port", DEFAULT_TASK_PORT)
    try:
        port = int(port_value)
    except (TypeError, ValueError):
        logger.warning(f"[ClusterTask] invalid cluster.task_port={port_value!r}, using {DEFAULT_TASK_PORT}")
        port = DEFAULT_TASK_PORT
    if not 0 < port <= 65535:
        logger.warning(f"[ClusterTask] cluster.task_port out of range: {port!r}, using {DEFAULT_TASK_PORT}")
        port = DEFAULT_TASK_PORT

    return str(host or DEFAULT_TASK_BIND_HOST), port

# ─────────────────────────────────────────────────────────────────
# 消息帧编解码（4 字节长度前缀 + JSON）
# ─────────────────────────────────────────────────────────────────
def _send_msg(sock: socket.socket, data: dict, sign: bool = False):
    """
    发送消息。如果 sign=True，则通过 SecurityLayer 进行签名封包。
    """
    payload = data
    if sign:
        payload = security_layer.sign_message(data)
        
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def _recv_msg(sock: socket.socket, verify: bool = False) -> Optional[dict]:
    """
    读取消息。如果 verify=True，则通过 SecurityLayer 验证签名并解包。
    """
    try:
        header = _recvall(sock, 4)
        if not header:
            return None
        length = struct.unpack(">I", header)[0]
        body = _recvall(sock, length)
        if not body:
            return None
        
        envelope = json.loads(body.decode("utf-8"))
        if verify:
            return security_layer.verify_message(envelope)
        return envelope
    except Exception as exc:
        logger.debug("[ClusterTask] failed to receive message: %s", exc, exc_info=True)
        return None


def _recvall(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


# ─────────────────────────────────────────────────────────────────
# 任务描述
# ─────────────────────────────────────────────────────────────────
@dataclass
class TaskSpec:
    task_id:    str
    source:     str   # 视频流 URL / 文件路径 / "camera:0"
    model_path: Optional[str] = None
    conf:       float = 0.5
    imgsz:      int   = 640
    device:     Optional[str] = None


# ─────────────────────────────────────────────────────────────────
# Worker 端：接收并执行推理任务
# ─────────────────────────────────────────────────────────────────
class ClusterWorkerServer:
    """
    从机服务端，监听统一配置中的 TCP 任务分发地址，接收主机推送的任务并执行推理。
    结果通过同一 TCP 连接以 JSON 流回传。
    """

    def __init__(
        self,
        on_task_start: Optional[Callable] = None,
        on_task_stop: Optional[Callable] = None,
        *,
        bind_host: Optional[str] = None,
        task_port: Optional[int] = None,
        config: Any = None,
        engine_factory: Optional[Callable[[Any], Any]] = None,
        cv2_module: Any = None,
    ):
        self._on_task_start = on_task_start
        self._on_task_stop  = on_task_stop
        self._stop  = threading.Event()
        self._current_task: Optional[str] = None
        self._task_thread: Optional[threading.Thread] = None
        self._config = config
        if self._config is None:
            try:
                self._config = get_config_manager()
            except Exception as exc:
                logger.warning(
                    "[Worker] 无法加载统一配置: %s",
                    exc,
                )
        self._engine_factory = engine_factory
        self._cv2 = cv2_module
        self._bind_host, self._task_port = load_cluster_task_network_config(
            self._config,
            bind_host=bind_host,
            task_port=task_port,
        )

    def start_background(self):
        t = threading.Thread(target=self._listen_loop, daemon=True, name="cluster-worker")
        t.start()
        logger.info(f"[Worker] 从机服务启动，监听 {self._bind_host}:{self._task_port}")

    def stop(self):
        self._stop.set()

    def _listen_loop(self):
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except OSError as e:
            logger.error(f"[Worker] socket 创建失败: {e}")
            return
        try:
            srv.bind((self._bind_host, self._task_port))
            srv.listen(5)
            srv.settimeout(2.0)
            while not self._stop.is_set():
                try:
                    conn, addr = srv.accept()
                    logger.info(f"[Worker] 收到连接: {addr}")
                    t = threading.Thread(
                        target=self._handle_conn,
                        args=(conn, addr),
                        daemon=True,
                    )
                    t.start()
                except socket.timeout as _:
                    continue  # 超时属于正常，继续循环
        except OSError as e:
            logger.error(f"[Worker] 端口 {self._task_port} 绑定失败: {e}")
        finally:
            srv.close()

    def _handle_conn(self, conn: socket.socket, addr):
        ip = addr[0]
        conn.settimeout(30.0)
        
        # 1. IP 白名单校验 (Strict 模式)
        mode = cluster_security_manager.get_mode()
        if mode == "strict":
            whitelist = cluster_security_manager.get_whitelist()
            if ip not in whitelist and ip != "127.0.0.1":
                logger.warning(f"[Worker] 拦截非白名单 IP 连接尝试: {ip}")
                cluster_security_manager.log_access(ip, "BLOCKED", "IP 不在白名单内 (Strict Mode)")
                conn.close()
                return

        try:
            # 2. 接收并验证签名
            msg = _recv_msg(conn, verify=True)
            if not msg:
                logger.warning(f"[Worker] 丢弃签名验证失败或过期的非法包: {ip}")
                cluster_security_manager.log_access(ip, "BLOCKED", "无效签名或重放攻击记录")
                _send_msg(conn, {"status": "error", "msg": "Security verification failed"})
                return

            # 验证成功，记录审计
            cluster_security_manager.log_access(ip, "ALLOWED", f"Action: {msg.get('action')}")
            
            action = msg.get("action")
            if action == "ping":
                _send_msg(conn, {"status": "pong", "busy": self._current_task is not None}, sign=True)
                return

            if action == "run_task":
                spec_dict = msg.get("spec", {})
                spec = TaskSpec(**spec_dict)
                self._current_task = spec.task_id
                if self._on_task_start:
                    self._on_task_start(spec)
                _send_msg(conn, {"status": "accepted", "task_id": spec.task_id}, sign=True)
                self._run_inference(spec, conn)

            elif action == "stop_task":
                self._current_task = None
                if self._on_task_stop:
                    self._on_task_stop()
                _send_msg(conn, {"status": "stopped"}, sign=True)

        except Exception as e:
            logger.error(f"[Worker] 连接处理异常: {e}")
        finally:
            conn.close()

    def _run_inference(self, spec: TaskSpec, conn: socket.socket):
        """执行推理并将检测结果持续回传给主机"""
        engine = None
        cap = None
        try:
            cv2 = self._get_cv2()
            engine = self._create_inference_engine()
            model_path = (
                str(spec.model_path).strip()
                if spec.model_path is not None
                else None
            )
            runtime_device = (
                str(spec.device).strip()
                if spec.device not in (None, "", "auto")
                else None
            )
            engine.load_model(
                model_path or None,
                runtime_device=runtime_device,
            )
            cap = cv2.VideoCapture(
                int(spec.source.split(":")[-1]) if spec.source.startswith("camera:") else spec.source
            )
            if cap is None or not cap.isOpened():
                raise RuntimeError(f"无法打开集群推理视频源: {spec.source}")
            frame_count = 0
            while self._current_task == spec.task_id:
                ret, frame = cap.read()
                if not ret:
                    break
                prediction_kwargs = {
                    "conf": spec.conf,
                    "imgsz": spec.imgsz,
                    "verbose": False,
                }
                if runtime_device is not None:
                    prediction_kwargs["device"] = runtime_device
                result = engine.predict(frame, **prediction_kwargs)
                detections = list(
                    getattr(result, "detections", []) or []
                )
                frame_count += 1
                payload = {
                    "type": "result",
                    "task_id": spec.task_id,
                    "frame": frame_count,
                    "num_detections": len(detections),
                    "classes": [
                        str(detection.class_name)
                        for detection in detections
                    ],
                    "fps_hint": cap.get(cv2.CAP_PROP_FPS),
                    "backend_status": build_backend_runtime_status(engine),
                }
                try:
                    _send_msg(conn, payload, sign=True)
                except Exception as exc:
                    logger.debug("[Worker] result stream closed: %s", exc, exc_info=True)
                    break
        except Exception as e:
            logger.error(f"[Worker] 推理异常: {e}")
            try:
                _send_msg(conn, {"type": "error", "msg": str(e)})
            except Exception as exc:
                logger.debug("[Worker] failed to send inference error payload: %s", exc, exc_info=True)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    logger.warning(
                        "[Worker] 视频源释放失败: %s",
                        exc,
                    )
            if engine is not None:
                try:
                    engine.release()
                except Exception as exc:
                    logger.warning(
                        "[Worker] 推理引擎释放失败: %s",
                        exc,
                    )
            self._current_task = None
            if self._on_task_stop:
                self._on_task_stop()

    def _create_inference_engine(self):
        if self._engine_factory is not None:
            return self._engine_factory(self._config)
        from yolov8.core.inference.inference_engine import InferenceEngine

        return InferenceEngine(self._config)

    def _get_cv2(self):
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        return self._cv2


# ─────────────────────────────────────────────────────────────────
# Master 端：向指定节点推送任务
# ─────────────────────────────────────────────────────────────────
class ClusterMasterClient:
    """
    主机客户端。每次调用产生一次 TCP 连接，发送任务后异步接收流式结果。
    on_result 回调在独立线程中触发，UI 层应通过 Signal 转发到主线程。
    """

    @staticmethod
    def ping(ip: str, timeout: float = 3.0, port: Optional[int] = None) -> str:
        """
        检查目标节点是否可接受任务。
        返回: 'ok', 'auth_failed', 'offline'
        """
        try:
            _host, resolved_port = load_cluster_task_network_config(task_port=port)
            with socket.create_connection((ip, resolved_port), timeout=timeout) as s:
                _send_msg(s, {"action": "ping"}, sign=True)
                resp = _recv_msg(s, verify=True)
                if resp and resp.get("status") == "pong":
                    return "ok"
                return "auth_failed"
        except Exception:
            return "offline"

    @staticmethod
    def send_task(ip: str, spec: TaskSpec,
                  on_result: Optional[Callable] = None,
                  timeout: float = 5.0,
                  port: Optional[int] = None):
        """
        非阻塞地向目标节点发送任务 (带签名校验)
        """
        def _worker():
            try:
                _host, resolved_port = load_cluster_task_network_config(task_port=port)
                with socket.create_connection((ip, resolved_port), timeout=timeout) as s:
                    _send_msg(s, {"action": "run_task", "spec": asdict(spec)}, sign=True)
                    resp = _recv_msg(s, verify=True)
                    if resp and resp.get("status") == "accepted":
                        logger.info(f"[Master] 节点 {ip} 已接受任务 {spec.task_id}")
                        s.settimeout(60.0)
                        while True:
                            payload = _recv_msg(s, verify=True)
                            if payload is None:
                                break
                            if on_result:
                                on_result(payload)
                            if payload.get("type") == "error":
                                break
                    else:
                        err_msg = resp.get("msg", "拒绝访问") if resp else "签名验证失败"
                        logger.warning(f"[Master] 节点 {ip} 拒绝任务: {err_msg}")
                        if on_result:
                            on_result({"type": "error", "msg": f"Security Error: {err_msg}"})
            except Exception as e:
                logger.error(f"[Master] 向 {ip} 推送任务失败: {e}")
                if on_result:
                    on_result({"type": "error", "msg": str(e)})

        threading.Thread(target=_worker, daemon=True,
                         name=f"master-{spec.task_id}").start()

    @staticmethod
    def stop_task(ip: str, timeout: float = 3.0, port: Optional[int] = None):
        try:
            _host, resolved_port = load_cluster_task_network_config(task_port=port)
            with socket.create_connection((ip, resolved_port), timeout=timeout) as s:
                _send_msg(s, {"action": "stop_task"}, sign=True)
                _recv_msg(s, verify=True)
        except Exception as e:
            logger.warning(f"[Master] 停止 {ip} 任务失败: {e}")
