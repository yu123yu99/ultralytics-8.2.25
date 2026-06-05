import concurrent.futures
import urllib.request
import urllib.error
import numpy as np
import cv2
import time

def make_image_bytes() -> bytes:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

def send_request(image_bytes, index):
    boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
    url = 'http://127.0.0.1:8000/api/v1/detect/image'
    
    # 构造 multipart/form-data
    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'
    ).encode('utf-8') + image_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')
    
    req = urllib.request.Request(url, data=body)
    req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
    
    try:
        start_time = time.time()
        with urllib.request.urlopen(req) as resp:
            status = resp.status
            content = resp.read().decode('utf-8')
            latency = time.time() - start_time
            return index, status, content, latency
    except urllib.error.HTTPError as e:
        latency = time.time() - start_time
        return index, e.code, e.read().decode('utf-8'), latency
    except Exception as e:
        latency = time.time() - start_time
        return index, 999, str(e), latency

def main():
    print("生成测试图像字节...")
    img_bytes = make_image_bytes()
    
    print("并发发送 30 个图像检测请求...")
    statuses = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=30) as executor:
        futures = [executor.submit(send_request, img_bytes, i) for i in range(30)]
        for future in concurrent.futures.as_completed(futures):
            idx, code, text, lat = future.result()
            statuses.append((code, text, lat))
            
    # 统计状态码
    code_counts = {}
    for code, text, lat in statuses:
        code_counts[code] = code_counts.get(code, 0) + 1
        if code == 503:
            print(f"触发熔断！请求耗时: {lat:.3f}秒, 响应: {text[:150]}")
            
    print("\n======= 测试结果统计 =======")
    for code, count in sorted(code_counts.items()):
        print(f"HTTP 状态码 {code}: {count} 次")

if __name__ == "__main__":
    main()
