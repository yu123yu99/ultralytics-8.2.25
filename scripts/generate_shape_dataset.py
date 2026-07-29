import cv2
import numpy as np
import argparse
import os
import random
import sys
# Windows GBK 终端兼容
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path


# ── 数据集工厂元数据协议 ──────────────────────────────────────────
# GUI 的 DatasetFactoryDialog 会自动扫描并读取此字典
DATASET_META = {
    "display_name": "几何形状 v3.0 专业版",
    "description": "生成含 16 类颜色+形状组合的 YOLO 数据集。含单体旋转、运动模糊、环境暗角、边缘截断及带框预览图自检功能。",
    "classes": [
        "red_circle",   "red_rectangle",   "red_triangle",   "red_pentagon",
        "green_circle", "green_rectangle", "green_triangle", "green_pentagon",
        "blue_circle",  "blue_rectangle",  "blue_triangle",  "blue_pentagon",
        "yellow_circle","yellow_rectangle","yellow_triangle","yellow_pentagon",
    ],
    "params": {}
}

try:
    import cv2
    import numpy as np
except ImportError:
    print("❌ 错误：缺少依赖库。请执行：pip install opencv-python numpy")
    sys.exit(1)


def _load_bg_images(bg_dir):
    if not bg_dir:
        return []
    root = Path(bg_dir)
    if not root.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [str(path) for path in sorted(root.iterdir()) if path.suffix.lower() in exts]


def _normalize_class_filter(selected_classes):
    if selected_classes in (None, ""):
        return []
    if isinstance(selected_classes, str):
        raw_items = selected_classes.replace(";", ",").split(",")
    else:
        raw_items = []
        for item in selected_classes:
            raw_items.extend(str(item).replace(";", ",").split(","))
    return [item.strip() for item in raw_items if item.strip()]


def apply_motion_blur(img, degree=10, angle=45):
    """应用定向运动模糊，模拟手抖或高速移动"""
    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    motion_blur_kernel = np.diag(np.ones(degree))
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M, (degree, degree))
    motion_blur_kernel = motion_blur_kernel / degree
    return cv2.filter2D(img, -1, motion_blur_kernel)

def add_advanced_shadow(img, x, y, size, shape_type, angle=0):
    """更真实的多向阴影逻辑"""
    shadow_mask = np.zeros_like(img, dtype=np.uint8)
    dist = random.randint(5, 15)
    # 根据光照方向计算阴影偏移
    s_x, s_y = int(x + dist), int(y + dist)
    blur_k = (size // 3) | 1
    
    # 在辅助层上绘制形状
    temp_layer = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    if shape_type == "circle":
        cv2.circle(temp_layer, (s_x, s_y), size // 2, 255, -1)
    elif shape_type == "rectangle":
        rect_pts = np.array([
            [s_x-size//2, s_y-size//2], [s_x+size//2, s_y-size//2], 
            [s_x+size//2, s_y+size//2], [s_x-size//2, s_y+size//2]
        ])
        M = cv2.getRotationMatrix2D((s_x, s_y), angle, 1)
        rect_pts = cv2.transform(np.array([rect_pts]), M)[0]
        cv2.fillPoly(temp_layer, [rect_pts.astype(np.int32)], 255)
    
    shadow_mask[temp_layer > 0] = (20, 20, 20)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (blur_k, blur_k), 0)
    return cv2.addWeighted(img, 1.0, shadow_mask, 0.4, 0)

def generate_v3_professional(
    output_dir=None,
    num_images=None,
    img_size=640,
    val_ratio=None,
    bg_dir=None,
    selected_classes=None,
):
    """
    【v3.0 专业版】数据集生成引擎
    支持从 FACTORY_* 环境变量接收 GUI 传递的参数。
    核心特性：
    - 单体随机旋转 (Per-object Rotation)
    - 运动模糊 (Motion Blur simulation)
    - 可视化样本验证 (Visual verification samples)
    - 真实干扰纹理 (Stipple/Cloud background)
    """
    # 优先读取 GUI 通过环境变量注入的参数
    output_dir = output_dir or os.environ.get("FACTORY_OUTPUT_DIR", "datasets/shape_v3_pro")
    num_images = int(os.environ.get("FACTORY_NUM_IMAGES", num_images or 500))
    val_ratio = float(os.environ.get("FACTORY_VAL_RATIO", val_ratio if val_ratio is not None else 0.2))

    shapes = ["circle", "rectangle", "triangle", "pentagon"]
    colors = ["red", "green", "blue", "yellow"]

    # 读取 GUI 传入的类别筛选列表（逗号分隔的 color_shape 字符串）
    selected_tokens = _normalize_class_filter(selected_classes) or _normalize_class_filter(
        os.environ.get("FACTORY_SELECTED_CLASSES", "")
    )
    if selected_tokens:
        selected = set(selected_tokens)
        # 提取被选中的颜色和形状（保持原始顺序）
        shapes = [s for s in shapes if any(f"{c}_{s}" in selected for c in colors)]
        colors = [c for c in colors if any(f"{c}_{s}" in selected for s in shapes)]
        if not shapes or not colors:
            print("⚠️ 没有可生成的类别，请检查选中项。")
            return

    classes = [f"{c}_{s}" for c in colors for s in shapes]
    # 如果有筛选，只保留用户选中的组合
    if selected_tokens:
        classes = [cls for cls in classes if cls in selected]
        if not classes:
            print("⚠️ 溡过筛选后没有匹配的类别。")
            return
    color_map = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0), "yellow": (0, 255, 255)}
    
    # 目录准备
    for sub in ["train/images", "train/labels", "val/images", "val/labels", "visualized_samples"]:
        os.makedirs(f"{output_dir}/{sub}", exist_ok=True)

    # 真实背景图片列表
    bg_dir = os.environ.get("FACTORY_BG_DIR", bg_dir or "").strip()
    bg_images = _load_bg_images(bg_dir)

    print("💎 正在启动【v3.0 专业版】生成引擎...")

    for i in range(num_images):
        split = "train" if i < num_images * (1 - val_ratio) else "val"
        
        # 1. 背景生成：优先使用真实背景，否则用仿工业纹理
        if bg_images:
            bg_path = random.choice(bg_images)
            bg = cv2.imread(bg_path)
            if bg is not None:
                img = cv2.resize(bg, (img_size, img_size))
                # 轻微模糊避免背景过于清晰抢戏
                img = cv2.GaussianBlur(img, (3, 3), 0)
            else:
                img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
                cv2.randu(img, (30, 30, 30), (70, 70, 70))
        else:
            img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            cv2.randu(img, (30, 30, 30), (70, 70, 70))
            mask = np.zeros((img_size, img_size), dtype=np.uint8)
            cv2.circle(mask, (img_size//2, img_size//2), int(img_size*0.8), 255, -1)
            mask = cv2.GaussianBlur(mask, (img_size//2|1, img_size//2|1), 0) / 255.0
            img = (img * mask[:, :, np.newaxis]).astype(np.uint8)

        # 2. 绘制随机背景干扰
        for _ in range(10):
            cv2.line(img, (random.randint(0, img_size), random.randint(0, img_size)), 
                     (random.randint(0, img_size), random.randint(0, img_size)), 
                     (random.randint(40, 90), random.randint(40, 90), random.randint(40, 90)), 1)

        # 3. 渲染目标物体
        num_objects = random.randint(2, 6)
        labels = []
        
        for _ in range(num_objects):
            c_name, s_name = random.choice(colors), random.choice(shapes)
            class_id = classes.index(f"{c_name}_{s_name}")
            size = random.randint(50, 140)
            x, y = random.randint(0, img_size), random.randint(0, img_size)
            angle = random.randint(0, 360) # 单体旋转
            
            # A. 阴影
            img = add_advanced_shadow(img, x, y, size, s_name, angle)
            
            # B. 物体渲染（带单体旋转后的蒙版叠放）
            layer = np.zeros_like(img)
            bgr = [int(v * random.uniform(0.8, 1.2)) for v in color_map[c_name]]
            
            if s_name == "circle":
                cv2.circle(layer, (x, y), size // 2, bgr, -1)
            else:
                side_count = 4 if s_name == "rectangle" else (3 if s_name == "triangle" else 5)
                pts = []
                for j in range(side_count):
                    rad = j * (2 * np.pi / side_count) + np.radians(angle)
                    px = int(x + (size // 2) * np.cos(rad))
                    py = int(y + (size // 2) * np.sin(rad))
                    pts.append([px, py])
                cv2.fillPoly(layer, [np.array(pts, np.int32)], bgr)
            
            mask = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY) > 0
            img[mask] = layer[mask]
            
            # C. 标注计算 (处理截断)
            x1, y1 = max(0, x - size // 2), max(0, y - size // 2)
            x2, y2 = min(img_size, x + size // 2), min(img_size, y + size // 2)
            w, h = x2 - x1, y2 - y1
            if w > 15 and h > 15:
                labels.append(f"{class_id} {(x1+w/2)/img_size} {(y1+h/2)/img_size} {w/img_size} {h/img_size}")

        # 4. 模拟动态交互效果
        if random.random() > 0.6:
            img = apply_motion_blur(img, degree=random.randint(5, 12), angle=random.randint(0, 360))
        
        # 5. 可视化校验单 (保存前5张作为买家秀)
        if i < 5:
            vis_img = img.copy()
            for lb in labels:
                cid, cx, cy, lw, lh = map(float, lb.split())
                ix, iy, iw, ih = int(cx*img_size), int(cy*img_size), int(lw*img_size), int(lh*img_size)
                cv2.rectangle(vis_img, (ix-iw//2, iy-ih//2), (ix+iw//2, iy+ih//2), (0, 255, 0), 2)
                cv2.putText(vis_img, classes[int(cid)], (ix-iw//2, iy-ih//2-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(f"{output_dir}/visualized_samples/check_{i}.jpg", vis_img)

        # 保存
        cv2.imwrite(f"{output_dir}/{split}/images/img_{i}.jpg", img)
        with open(f"{output_dir}/{split}/labels/img_{i}.txt", "w") as f:
            f.write("\n".join(labels))
            
        if (i + 1) % 100 == 0:
            print(f"已生成: {i + 1}/{num_images}")

    # 完善 data.yaml
    with open(f"{output_dir}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(output_dir)}\ntrain: train/images\nval: val/images\n" + 
                "names:\n" + "\n".join([f"  {k}: {v}" for k, v in enumerate(classes)]))
    
    print(f"✅ 生成完成！请查看预览图核验标注精度: {os.path.abspath(output_dir)}/visualized_samples")

def _build_arg_parser():
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO shape dataset.")
    parser.add_argument("--output-dir", default=None, help="Output dataset directory.")
    parser.add_argument("--num-images", type=int, default=None, help="Number of images to generate.")
    parser.add_argument("--img-size", type=int, default=640, help="Square image size in pixels.")
    parser.add_argument("--val-ratio", type=float, default=None, help="Validation split ratio.")
    parser.add_argument("--bg-dir", default=None, help="Optional background image directory.")
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional color_shape filters, for example red_circle blue_triangle.",
    )
    return parser


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    generate_v3_professional(
        output_dir=args.output_dir,
        num_images=args.num_images,
        img_size=args.img_size,
        val_ratio=args.val_ratio,
        bg_dir=args.bg_dir,
        selected_classes=args.classes,
    )


if __name__ == "__main__":
    main()
