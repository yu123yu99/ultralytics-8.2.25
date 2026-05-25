import argparse
import os
import shutil
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor


DEFAULT_DATAROOT = "datasets/nuimages"
DEFAULT_OUTPUT_DIR = "datasets/nuimages_yolo"
DEFAULT_VERSIONS = ("v1.0-val", "v1.0-train")
DEFAULT_MAX_WORKERS = 8


def _load_nuimages_class():
    try:
        from nuimages import NuImages
    except ImportError as exc:  # pragma: no cover - depends on optional external package
        raise RuntimeError(
            "缺少 nuimages 依赖，请先安装 nuimages-devkit 或在对应环境中运行。"
        ) from exc
    return NuImages


def _parse_versions(value: str | None) -> list[str]:
    if not value:
        return list(DEFAULT_VERSIONS)
    return [item.strip() for item in value.split(",") if item.strip()]


def _resolve_conversion_options(
    *,
    dataroot: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    versions: str | None = None,
    max_workers: int | None = None,
) -> tuple[Path, Path, list[str], int]:
    resolved_root = Path(dataroot or os.environ.get("NUIMAGES_ROOT", DEFAULT_DATAROOT))
    resolved_output = Path(
        output_dir or os.environ.get("NUIMAGES_YOLO_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    )
    resolved_versions = _parse_versions(versions or os.environ.get("NUIMAGES_VERSIONS"))
    resolved_workers = max_workers
    if resolved_workers is None:
        resolved_workers = int(os.environ.get("NUIMAGES_CONVERT_WORKERS", DEFAULT_MAX_WORKERS))
    return resolved_root, resolved_output, resolved_versions, max(1, resolved_workers)

def restructure_dataset_if_needed(dataroot):
    """
    检查如果 nuImages 的元数据和样本在下层的两层文件夹里，将它们移到根目录 dataroot 下
    以便官方的 NuImages API 直接读取。
    """
    dataroot_dir = Path(dataroot)
    
    metadata_dir = dataroot_dir / 'nuimages-v1.0-all-metadata' / 'nuimages-v1.0-all-metadata'
    samples_dir = dataroot_dir / 'nuimages-v1.0-all-samples' / 'samples'
    
    # 移动 metadata
    if metadata_dir.exists():
        print(f"Relocating metadata from {metadata_dir} to {dataroot_dir}...")
        for item in metadata_dir.iterdir():
            dest = dataroot_dir / item.name
            if not dest.exists():
                shutil.move(str(item), str(dest))
                
    # 移动 samples
    if samples_dir.exists():
        print(f"Relocating samples from {samples_dir} to {dataroot_dir}...")
        dest = dataroot_dir / 'samples'
        if not dest.exists():
            shutil.move(str(samples_dir), str(dest))
            
    print("Dataset restructuring verified.")

def convert_nuimages_to_yolo(
    *,
    dataroot: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    versions: str | None = None,
    max_workers: int | None = None,
) -> Path:
    dataroot_path, output_dir, splits, max_workers = _resolve_conversion_options(
        dataroot=dataroot,
        output_dir=output_dir,
        versions=versions,
        max_workers=max_workers,
    )
    NuImages = _load_nuimages_class()
    
    restructure_dataset_if_needed(dataroot_path)
    
    for split in ['val', 'train']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
    def process_file_and_label(task):
        img_path, out_img_path, out_label_path, label_lines = task
        if not out_img_path.exists():
            shutil.copy2(img_path, out_img_path)
        with open(out_label_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(label_lines) + '\n')

    for version in splits:
        print(f"Loading metadata for {version}...")
        try:
            nuim = NuImages(dataroot=str(dataroot_path), version=version, verbose=True, lazy=True)
        except Exception as e:
            print(f"Warning: Failed to load {version}. Skip. Error: {e}")
            continue

        split_name = 'val' if 'val' in version else 'train'
        
        categories = nuim.category
        cat_token_to_id = {cat['token']: idx for idx, cat in enumerate(categories)}
        
        # 写入 yaml
        with open(output_dir / 'nuimages.yaml', 'w', encoding='utf-8') as f:
            f.write(f"path: {output_dir.as_posix()}\n")
            f.write(f"train: images/train\n")
            f.write(f"val: images/val\n\nnames:\n")
            for idx, cat in enumerate(categories):
                f.write(f"  {idx}: {cat['name']}\n")
                
        print(f"Gathering annotations for {version}...")
        ann_by_sample_data = {}
        for ann in nuim.object_ann:
            sd_token = ann['sample_data_token']
            if sd_token not in ann_by_sample_data:
                ann_by_sample_data[sd_token] = []
            ann_by_sample_data[sd_token].append(ann)
            
        tasks = []
        for sd_token, anns in tqdm(ann_by_sample_data.items(), desc=f"Preparing tasks for {version}"):
            sd = nuim.get('sample_data', sd_token)
            img_path = dataroot_path / sd['filename']
            if not img_path.exists():
                continue
                
            width = sd['width']
            height = sd['height']
            
            label_lines = []
            for ann in anns:
                cat_id = cat_token_to_id[ann['category_token']]
                xmin, ymin, xmax, ymax = ann['bbox'] # nuimages bbox:[xmin, ymin, xmax, ymax]
                
                w = xmax - xmin
                h = ymax - ymin
                xc = xmin + w / 2
                yc = ymin + h / 2
                
                xc /= width
                yc /= height
                w /= width
                h /= height
                
                label_lines.append(f"{cat_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                
            if label_lines:
                out_img_name = img_path.name
                out_label_name = img_path.stem + '.txt'
                
                out_img_path = output_dir / 'images' / split_name / out_img_name
                out_label_path = output_dir / 'labels' / split_name / out_label_name
                
                tasks.append((img_path, out_img_path, out_label_path, label_lines))
                
        print(f"Executing I/O for {version} with {len(tasks)} files...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(tqdm(executor.map(process_file_and_label, tasks), total=len(tasks), desc=f"Copying files for {version}"))
    return output_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert nuImages annotations to YOLO format.")
    parser.add_argument("--dataroot", default=None, help="nuImages 根目录，默认读取 NUIMAGES_ROOT 或 datasets/nuimages")
    parser.add_argument("--output-dir", default=None, help="YOLO 输出目录，默认读取 NUIMAGES_YOLO_OUTPUT_DIR 或 datasets/nuimages_yolo")
    parser.add_argument("--versions", default=None, help="逗号分隔的 nuImages 版本列表，例如 v1.0-val,v1.0-train")
    parser.add_argument("--workers", type=int, default=None, help="复制文件的并发线程数，默认读取 NUIMAGES_CONVERT_WORKERS 或 8")
    return parser.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    converted_dir = convert_nuimages_to_yolo(
        dataroot=args.dataroot,
        output_dir=args.output_dir,
        versions=args.versions,
        max_workers=args.workers,
    )
    print(f"Done! The dataset is ready at {converted_dir}")
