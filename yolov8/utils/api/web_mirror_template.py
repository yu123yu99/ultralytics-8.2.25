"""Self-contained browser UI for the web mirror service."""

from __future__ import annotations

import json

from yolov8.utils.api.web_mirror_config import WebMirrorSettings


_PAGE_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>YOLOSHOW 实时镜像</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
      background: #0b0e13;
      color: #eef2f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: #0b0e13;
      letter-spacing: 0;
      overflow: hidden;
    }
    button { font: inherit; }
    .shell {
      height: 100vh;
      height: 100dvh;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      overflow: hidden;
    }
    .topbar {
      min-height: 58px;
      display: flex;
      align-items: center;
      gap: 18px;
      padding: 10px clamp(14px, 3vw, 34px);
      border-bottom: 1px solid #252b36;
      background: #11151c;
    }
    .brand {
      font-size: 17px;
      font-weight: 700;
      white-space: nowrap;
    }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
      color: #aeb7c5;
      font-size: 13px;
    }
    .status-dot {
      width: 9px;
      height: 9px;
      flex: 0 0 auto;
      border-radius: 50%;
      background: #737c8c;
    }
    .status[data-state="online"] .status-dot { background: #3ddc97; }
    .status[data-state="warning"] .status-dot { background: #f6c453; }
    .status[data-state="offline"] .status-dot { background: #ff6577; }
    .actions {
      margin-left: auto;
      display: flex;
      gap: 8px;
    }
    .action {
      min-height: 36px;
      padding: 7px 13px;
      border: 1px solid #343c49;
      border-radius: 6px;
      background: #171c25;
      color: #e8edf5;
      cursor: pointer;
    }
    .action:hover { background: #202734; border-color: #536072; }
    .action:focus-visible { outline: 2px solid #75a7ff; outline-offset: 2px; }
    .stage {
      position: relative;
      display: grid;
      place-items: center;
      min-height: 0;
      overflow: hidden;
      background: #050608;
    }
    #canvas, #fallback {
      display: block;
      width: 100%;
      height: 100%;
      min-width: 0;
      min-height: 0;
      object-fit: contain;
      background: #050608;
    }
    #fallback { display: none; }
    .empty {
      position: absolute;
      inset: 0;
      display: grid;
      place-content: center;
      gap: 8px;
      padding: 24px;
      text-align: center;
      color: #8f99a8;
      pointer-events: none;
    }
    .empty strong { color: #d8dee8; font-size: 18px; }
    .empty[hidden] { display: none; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(90px, 1fr));
      border-top: 1px solid #252b36;
      background: #11151c;
    }
    .metric {
      min-width: 0;
      padding: 12px clamp(12px, 2vw, 24px);
      border-right: 1px solid #252b36;
    }
    .metric:last-child { border-right: 0; }
    .metric-label {
      display: block;
      margin-bottom: 3px;
      color: #8f99a8;
      font-size: 11px;
    }
    .metric-value {
      display: block;
      overflow: hidden;
      color: #f4f7fb;
      font-size: 15px;
      font-variant-numeric: tabular-nums;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    @media (max-width: 640px) {
      .topbar { flex-wrap: wrap; gap: 10px; }
      .status { order: 3; flex-basis: 100%; }
      .actions { margin-left: auto; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metric:nth-child(2) { border-right: 0; }
      .metric:nth-child(-n+2) { border-bottom: 1px solid #252b36; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div class="brand">YOLOSHOW 实时镜像</div>
      <div id="status" class="status" data-state="warning" role="status">
        <span class="status-dot" aria-hidden="true"></span>
        <span id="statusText">正在连接</span>
      </div>
      <div class="actions">
        <button id="pauseButton" class="action" type="button">暂停</button>
        <button id="snapshotButton" class="action" type="button">截图</button>
      </div>
    </header>
    <section class="stage" aria-label="实时推理画面">
      <canvas id="canvas"></canvas>
      <img id="fallback" alt="实时推理画面">
      <div id="empty" class="empty">
        <strong>等待视频帧</strong>
        <span>服务连接后画面会自动显示</span>
      </div>
    </section>
    <footer class="metrics">
      <div class="metric"><span class="metric-label">传输</span><span id="transport" class="metric-value">--</span></div>
      <div class="metric"><span class="metric-label">帧率</span><span id="fps" class="metric-value">0.0 FPS</span></div>
      <div class="metric"><span class="metric-label">分辨率</span><span id="resolution" class="metric-value">--</span></div>
      <div class="metric"><span class="metric-label">客户端</span><span id="clients" class="metric-value">0</span></div>
    </footer>
  </main>
  <script>
    "use strict";
    const runtime = __RUNTIME_CONFIG__;
    const pageUrl = new URL(window.location.href);
    const token = pageUrl.searchParams.get("token") || "";
    if (pageUrl.searchParams.has("token")) {
      pageUrl.searchParams.delete("token");
      history.replaceState(null, "", pageUrl.pathname + pageUrl.search + pageUrl.hash);
    }

    const canvas = document.getElementById("canvas");
    const context = canvas.getContext("2d", { alpha: false });
    const fallback = document.getElementById("fallback");
    const empty = document.getElementById("empty");
    const status = document.getElementById("status");
    const statusText = document.getElementById("statusText");
    const transport = document.getElementById("transport");
    const fps = document.getElementById("fps");
    const resolution = document.getElementById("resolution");
    const clients = document.getElementById("clients");
    const pauseButton = document.getElementById("pauseButton");
    const snapshotButton = document.getElementById("snapshotButton");

    let socket = null;
    let reconnectTimer = null;
    let paused = false;
    let framesInWindow = 0;
    let windowStartedAt = performance.now();
    let fallbackActive = false;

    function setStatus(state, text) {
      status.dataset.state = state;
      statusText.textContent = text;
    }

    function authenticatedUrl(path, protocol = window.location.protocol) {
      const url = new URL(`${protocol}//${window.location.host}${path}`);
      if (token) url.searchParams.set("token", token);
      return url;
    }

    function sendControl(action) {
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "control", action }));
      }
    }

    async function drawFrame(payload) {
      if (paused) return;
      try {
        const bitmap = await createImageBitmap(new Blob([payload], { type: "image/jpeg" }));
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        context.drawImage(bitmap, 0, 0);
        bitmap.close();
        empty.hidden = true;
        resolution.textContent = `${canvas.width} x ${canvas.height}`;
        framesInWindow += 1;
        const now = performance.now();
        const elapsed = now - windowStartedAt;
        if (elapsed >= 1000) {
          fps.textContent = `${(framesInWindow * 1000 / elapsed).toFixed(1)} FPS`;
          framesInWindow = 0;
          windowStartedAt = now;
        }
      } catch (_error) {
        setStatus("warning", "帧解码失败");
      }
    }

    function activateFallback() {
      if (fallbackActive) return;
      fallbackActive = true;
      canvas.style.display = "none";
      fallback.style.display = "block";
      fallback.src = authenticatedUrl("/video_feed").toString();
      transport.textContent = "MJPEG";
      empty.hidden = true;
    }

    function connect() {
      clearTimeout(reconnectTimer);
      if (!("WebSocket" in window)) {
        activateFallback();
        setStatus("warning", "使用兼容传输");
        return;
      }
      const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(authenticatedUrl("/ws", wsProtocol));
      socket.binaryType = "arraybuffer";
      socket.onopen = () => {
        fallbackActive = false;
        fallback.removeAttribute("src");
        fallback.style.display = "none";
        canvas.style.display = "block";
        transport.textContent = "WebSocket";
        setStatus("online", "已连接");
      };
      socket.onmessage = event => {
        if (typeof event.data === "string") {
          try {
            const message = JSON.parse(event.data);
            if (message.type === "ready" || message.type === "status") {
              clients.textContent = String(message.clients ?? 0);
            }
          } catch (_error) {
            setStatus("warning", "收到无效状态");
          }
          return;
        }
        drawFrame(event.data);
      };
      socket.onerror = () => setStatus("offline", "连接异常");
      socket.onclose = () => {
        setStatus("offline", "连接已断开");
        transport.textContent = "--";
        reconnectTimer = setTimeout(connect, runtime.reconnectDelayMs);
      };
    }

    async function refreshHealth() {
      try {
        const response = await fetch(authenticatedUrl("/health"), { cache: "no-store" });
        if (!response.ok) return;
        const data = await response.json();
        clients.textContent = String(data.clients ?? 0);
      } catch (_error) {
        if (!socket || socket.readyState !== WebSocket.OPEN) setStatus("offline", "服务不可达");
      }
    }

    pauseButton.addEventListener("click", () => {
      paused = !paused;
      pauseButton.textContent = paused ? "继续" : "暂停";
      sendControl(paused ? "pause" : "resume");
    });
    snapshotButton.addEventListener("click", () => {
      canvas.toBlob(blob => {
        if (!blob) return;
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = `yoloshow-${new Date().toISOString().replaceAll(":", "-")}.jpg`;
        link.click();
        URL.revokeObjectURL(link.href);
      }, "image/jpeg");
      sendControl("snapshot");
    });
    window.addEventListener("beforeunload", () => {
      clearTimeout(reconnectTimer);
      if (socket) socket.close();
    });

    connect();
    refreshHealth();
    setInterval(refreshHealth, runtime.healthPollIntervalMs);
  </script>
</body>
</html>
"""


def render_web_mirror_page(settings: WebMirrorSettings) -> str:
    runtime_config = json.dumps(settings.browser_config(), ensure_ascii=True, separators=(",", ":"))
    return _PAGE_TEMPLATE.replace("__RUNTIME_CONFIG__", runtime_config)


__all__ = ["render_web_mirror_page"]
