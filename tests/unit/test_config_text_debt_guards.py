from pathlib import Path
import ast


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_LITERAL = "yolov8/weights/yolov8n.pt"

DEFAULT_MODEL_RUNTIME_TARGETS = (
    PROJECT_ROOT / "yolov8" / "api" / "model_routes.py",
    PROJECT_ROOT / "yolov8" / "commands" / "webcam.py",
    PROJECT_ROOT / "yolov8" / "data" / "active_sampler.py",
    PROJECT_ROOT / "yolov8" / "data" / "auto_finetune_executor.py",
    PROJECT_ROOT / "yolov8" / "data" / "data_flywheel.py",
    PROJECT_ROOT / "yolov8" / "core" / "video_detector.py",
    PROJECT_ROOT / "yolov8" / "config" / "config_utils.py",
)

DEFAULT_MODEL_CODE_ROOTS = (
    PROJECT_ROOT / "yolov8" / "gui",
    PROJECT_ROOT / "yolov8" / "utils" / "system",
    PROJECT_ROOT / "yolov8" / "core",
    PROJECT_ROOT / "yolov8" / "data",
)

OPS_TEXT_TARGETS = (
    PROJECT_ROOT / "yolov8" / "utils" / "ops_policy_runtime.py",
    PROJECT_ROOT / "yolov8" / "utils" / "ops_feature_hub_extra_records.py",
)

KNOWN_MOJIBAKE_MARKERS = (
    "鏀朵欢",
    "宸℃",
    "浠诲姟",
    "鍚屾",
    "绔欑偣",
    "鍥炴粴",
    "闄嶇骇",
    "涓婂崌",
    "楂橀",
    "澶勭疆",
    "鍛ㄦ姤",
    "澶辫触",
    "寮傚父",
    "璧勬簮",
    "寰呴",
    "妯″瀷",
    "鍙戝竷",
    "椋庨櫓",
    "娴?",
    "浣?",
)


def test_runtime_model_fallbacks_use_shared_default_constant():
    hits = []

    for path in DEFAULT_MODEL_RUNTIME_TARGETS:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if DEFAULT_MODEL_LITERAL in line:
                hits.append(f"{path.relative_to(PROJECT_ROOT)}:{lineno}")

    assert hits == []


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    nodes: set[ast.AST] = set()
    candidates = [tree, *(node for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))]
    for node in candidates:
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            nodes.add(body[0].value)
    return nodes


def test_runtime_code_roots_do_not_embed_default_model_literal():
    hits = []

    for root in DEFAULT_MODEL_CODE_ROOTS:
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8").lstrip("\ufeff")
            tree = ast.parse(source, filename=str(path))
            ignored_docstrings = _docstring_nodes(tree)
            for node in ast.walk(tree):
                if node in ignored_docstrings:
                    continue
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and DEFAULT_MODEL_LITERAL in node.value:
                    hits.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")

    assert hits == []


def test_radar_page_uses_canonical_blackbox_config_keys():
    text = (PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "radar_3d_page.py").read_text(encoding="utf-8")

    assert "vision.blackbox" not in text


def test_ops_runtime_text_files_have_no_known_mojibake_markers():
    hits = []

    for path in OPS_TEXT_TARGETS:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            markers = [marker for marker in KNOWN_MOJIBAKE_MARKERS if marker in line]
            if markers:
                hits.append(f"{path.relative_to(PROJECT_ROOT)}:{lineno}: {markers}")

    assert hits == []
