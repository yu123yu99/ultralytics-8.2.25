# Ultralytics YOLO 🚀, AGPL-3.0 license

import ast
import contextlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.modules import (
    AIFI,
    C1,
    C2,
    C3,
    C3TR,
    OBB,
    SPP,
    SPPF,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    ImagePoolingAttn,
    C3Ghost,
    C3x,
    Classify,
    Concat,
    Conv,
    Conv2,  # noqa: F401 - resolved dynamically by parse_model()
    ConvTranspose,
    Detect,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    HGBlock,
    HGStem,
    Pose,
    RepC3,
    RepConv,  # noqa: F401 - resolved dynamically by parse_model()
    ResNetLayer,
    RTDETRDecoder,
    Segment,
    WorldDetect,
)
from ultralytics.utils import (
    DEFAULT_CFG_DICT,
    DEFAULT_CFG_KEYS,
    LOGGER,
    colorstr,
    emojis,
)
from yolov8.utils.compatibility_shim import yaml_load
from ultralytics.utils.checks import check_requirements, check_suffix, check_yaml
from ultralytics.utils.ops import make_divisible

try:
    from yolocode.yolov10.nn.modules import v10Detect
    from yolocode.yolov10.utils.loss import v10DetectLoss
except ImportError:
    v10Detect = None
    v10DetectLoss = None

try:
    import thop
except ImportError:
    thop = None


from yolov8.models.yolov8.base import BaseModel as BaseModel
from yolov8.models.yolov8.pose import PoseModel as PoseModel
from yolov8.models.yolov8.segment import SegmentationModel as SegmentationModel


# DetectionModel has been migrated to yolov8.models.yolov8.detect
# We need to import it here, but there's a circular dependency:
# - detect.py imports parse_model from tasks.py
# - tasks.py needs DetectionModel for class inheritance
# Solution: Import DetectionModel after parse_model is defined (at the end of file)
# For now, we'll use a forward reference approach
# Import DetectionModel using a lazy import mechanism
def _get_DetectionModel():
    """Lazy import DetectionModel to avoid circular dependency."""
    from yolov8.models.yolov8.detect import DetectionModel

    return DetectionModel


# Create a temporary placeholder that will be replaced after parse_model is defined
# We'll import DetectionModel at the end of the file
DetectionModel = None  # Will be set at end of file


# ClassificationModel has been migrated to yolov8.models.yolov8.classify
# Import it here for backward compatibility using lazy import to avoid circular dependency
# (classify.py imports parse_model from tasks.py, so we need lazy import)
def __getattr__(name):
    """Lazy import for migrated classes to avoid circular dependency."""
    lazy_imports = {
        "ClassificationModel": "yolov8.models.yolov8.classify",
        "OBBModel": "yolov8.models.yolov8.obb",
        "RTDETRDetectionModel": "yolov8.models.yolov8.rtdetr",
        "WorldModel": "yolov8.models.yolov8.world",
        "YOLOv10DetectionModel": "yolov8.models.yolov8.yolov10",
    }
    if name in lazy_imports:
        module_path = lazy_imports[name]
        module = __import__(module_path, fromlist=[name])
        cls = getattr(module, name)
        # Cache it in the module namespace for subsequent access
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Set migrated classes to None initially - will be set on first access via __getattr__
ClassificationModel = None
OBBModel = None
RTDETRDetectionModel = None
WorldModel = None
YOLOv10DetectionModel = None

# YOLOv10DetectionModel has been migrated to yolov8.models.yolov8.yolov10
# Import it here for backward compatibility using lazy import
# (see __getattr__ above)


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Function generates the YOLO network's final layer."""
        y = [module(x, augment, profile, visualize)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, HW, C)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def temporary_modules(modules=None):
    """
    Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code,
    where you've moved a module from one location to another, but you still want to support the old import
    paths for backwards compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.

    Example:
        ```python
        with temporary_modules({'old.module.path': 'new.module.path'}):
            import old.module.path  # this will now import new.module.path
        ```

    Note:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if not modules:
        modules = {}

    import importlib
    import sys

    try:
        # Set modules in sys.modules under their old name
        for old, new in modules.items():
            sys.modules[old] = importlib.import_module(new)

        yield
    finally:
        # Remove the temporary module paths
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


def torch_safe_load(weight):
    """
    This function attempts to load a PyTorch model with the torch.load() function. If a ModuleNotFoundError is raised,
    it catches the error, logs a warning message, and attempts to install the missing module via the
    check_requirements() function. After installation, the function again attempts to load the model using torch.load().

    Args:
        weight (str): The file path of the PyTorch model.

    Returns:
        (dict): The loaded PyTorch model.
    """
    from ultralytics.utils.downloads import attempt_download_asset

    from yolov8.utils.shim_plugin import ModuleShimPlugin
    from yolov8.utils.plugin_manager import create_plugin_manager

    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)  # search online if missing locally

    # 初始化插件管理器和映射插件
    pm = create_plugin_manager(LOGGER)
    mappings = {
        "ultralytics.yolo.utils": "ultralytics.utils",
        "ultralytics.yolo.v8": "yolov8.yolocode.yolov8",
        "ultralytics.yolo.data": "ultralytics.data",
        "ultralytics.nn.modules": "yolov8.yolocode.yolov8.nn.modules",
        "ultralytics.nn.tasks": "yolov8.yolocode.yolov8.nn.tasks",
    }

    # 针对特定版本的动态扩展（如 YOLOv10）
    if "yolov10" in str(file):
        mappings.update(
            {
                "ultralytics.nn.modules.block": "yolocode.yolov10.nn.modules.block",
                "ultralytics.nn.modules.head": "yolocode.yolov10.nn.modules.head",
                "ultralytics.nn.tasks": __name__,
            }
        )

    shim = ModuleShimPlugin(mapping=mappings)

    try:
        # 在加载模型前进行动态映射
        if not shim.initialize(pm):
            LOGGER.warning(
                "Module shim initialization failed, falling back to standard load."
            )

        from yolov8.utils.security import safe_torch_load

        ckpt = safe_torch_load(file, map_location="cpu", weights_only=False)

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name == "models":
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained "
                    f"with https://github.com/ultralytics/yolov5.\nThis model is NOT forwards compatible with "
                    f"YOLOv8 at https://github.com/ultralytics/ultralytics."
                    f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                    f"run a command with an official YOLOv8 model, i.e. 'yolo predict model=yolov8n.pt'"
                )
            ) from e
        LOGGER.warning(
            f"WARNING ⚠️ {weight} appears to require '{e.name}', which is not in ultralytics requirements."
            f"\nAutoInstall will run now for '{e.name}' but this feature will be removed in the future."
            f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
            f"run a command with an official YOLOv8 model, i.e. 'yolo predict model=yolov8n.pt'"
        )
        check_requirements(e.name)  # install missing module
        from yolov8.utils.security import safe_torch_load

        ckpt = safe_torch_load(file, map_location="cpu")
    finally:
        shim.cleanup()

    if not isinstance(ckpt, dict):
        # File is likely a YOLO instance saved with i.e. torch.save(model, "saved_model.pt")
        LOGGER.warning(
            f"WARNING ⚠️ The file '{weight}' appears to be improperly saved or formatted. "
            f"For optimal results, use model.save('filename.pt') to correctly save YOLO models."
        )
        ckpt = {"model": ckpt.model}

    return ckpt, file  # load


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    """Loads an ensemble of models weights=[a,b,c] or a single model weights=[a] or weights=a."""

    ensemble = Ensemble()
    for weight_source in weights if isinstance(weights, list) else [weights]:
        ckpt, loaded_weight = torch_safe_load(weight_source)  # load ckpt
        args = (
            {**DEFAULT_CFG_DICT, **ckpt["train_args"]} if "train_args" in ckpt else None
        )  # combined args
        model = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

        # Model compatibility updates
        model.args = args  # attach args to model
        model.pt_path = loaded_weight  # attach *.pt file path to model
        model.task = guess_model_task(model)
        if not hasattr(model, "stride"):
            model.stride = torch.tensor([32.0])

        # Append
        ensemble.append(
            model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()
        )  # model in eval mode

    # Module updates
    for m in ensemble.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace

    # Return model
    if len(ensemble) == 1:
        return ensemble[-1]

    # Return ensemble
    LOGGER.info(f"Ensemble created with {weights}\n")
    for k in "names", "nc", "yaml":
        setattr(ensemble, k, getattr(ensemble[0], k))
    ensemble.stride = ensemble[
        int(torch.argmax(torch.tensor([m.stride.max() for m in ensemble])))
    ].stride
    if not all(ensemble[0].nc == m.nc for m in ensemble):
        raise ValueError(f"Models differ in class counts {[m.nc for m in ensemble]}")
    return ensemble


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    """Loads a single model weights."""
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {
        **DEFAULT_CFG_DICT,
        **(ckpt.get("train_args", {})),
    }  # combine model and default args, preferring model args
    model = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

    # Model compatibility updates
    model.args = {
        k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS
    }  # attach args to model
    model.pt_path = weight  # attach *.pt file path to model
    model.task = guess_model_task(model)
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = (
        model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()
    )  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace

    # Return model and ckpt
    return model, ckpt


_ACTIVATION_TYPES = {
    name: getattr(nn, name)
    for name in (
        "ELU",
        "GELU",
        "Hardswish",
        "LeakyReLU",
        "Mish",
        "ReLU",
        "ReLU6",
        "SELU",
        "SiLU",
        "Softplus",
    )
}


def _resolve_activation(expression: str) -> nn.Module:
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid activation expression: {expression!r}") from exc

    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "nn"
    ):
        raise ValueError(f"Unsupported activation expression: {expression!r}")

    activation_type = _ACTIVATION_TYPES.get(node.func.attr)
    if activation_type is None or any(keyword.arg is None for keyword in node.keywords):
        raise ValueError(f"Unsupported activation expression: {expression!r}")

    try:
        args = [ast.literal_eval(argument) for argument in node.args]
        kwargs = {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords
        }
        return activation_type(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid activation arguments: {expression!r}") from exc


def parse_model(d, ch, verbose=True):  # model_dict, input_channels(3)
    """Parse a YOLO model.yaml dictionary into a PyTorch model."""
    # Args
    max_channels = float("inf")
    nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
    depth, width, kpt_shape = (
        d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape")
    )
    if scales:
        scale = d.get("scale")
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(
                f"WARNING ⚠️ no model scale passed. Assuming scale='{scale}'."
            )
        depth, width, max_channels = scales[scale]

    if act:
        Conv.default_act = _resolve_activation(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(
            f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}"
        )
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    for i, (f, raw_repeats, module_name, raw_args) in enumerate(
        d["backbone"] + d["head"]
    ):  # from, number, module, args
        module_kwargs = {}
        m = (
            getattr(torch.nn, module_name[3:])
            if "nn." in module_name
            else globals()[module_name]
        )  # get module
        args = list(raw_args)
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

        n = n_ = (
            max(round(raw_repeats * depth), 1)
            if raw_repeats > 1
            else raw_repeats
        )  # depth gain
        if m in (
            Classify,
            Conv,
            ConvTranspose,
            GhostConv,
            Bottleneck,
            GhostBottleneck,
            SPP,
            SPPF,
            DWConv,
            Focus,
            BottleneckCSP,
            C1,
            C2,
            C2f,
            C2fAttn,
            C3,
            C3TR,
            C3Ghost,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            RepC3,
        ):
            c1, c2 = ch[f], args[0]
            if (
                c2 != nc
            ):  # if c2 not equal to number of classes (i.e. for Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is C2fAttn:
                args[1] = make_divisible(
                    min(args[1], max_channels // 2) * width, 8
                )  # embed channels
                args[2] = int(
                    max(round(min(args[2], max_channels // 2 // 32)) * width, 1)
                    if args[2] > 1
                    else args[2]
                )  # num heads

            args = [c1, c2, *args[1:]]
            if m in (
                BottleneckCSP,
                C1,
                C2,
                C2f,
                C2fAttn,
                C3,
                C3TR,
                C3Ghost,
                C3x,
                RepC3,
            ):
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is AIFI:
            args = [ch[f], *args]
        elif m in (HGStem, HGBlock):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)  # number of repeats
                n = 1
        elif m is ResNetLayer:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in (Detect, WorldDetect, Segment, Pose, OBB):
            # `ch` has always been the final semantic argument for detection
            # heads, but newer Ultralytics releases inserted reg_max/end2end
            # before it. Passing it by keyword supports both signatures.
            module_kwargs["ch"] = tuple(ch[x] for x in f)
            if m is Segment:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
        elif m is ImagePoolingAttn:
            args.insert(1, tuple(ch[x] for x in f))
        elif m is RTDETRDecoder:  # special case, channels arg must be passed in index 1
            args.insert(1, [ch[x] for x in f])
        else:
            c2 = ch[f]

        m_ = (
            nn.Sequential(*(m(*args, **module_kwargs) for _ in range(n)))
            if n > 1
            else m(*args, **module_kwargs)
        )  # module
        t = str(m)[8:-2].replace("__main__.", "")  # module type
        m_.np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
        if verbose:
            LOGGER.info(
                f"{i:>3}{str(f):>20}{n_:>3}{m_.np:10.0f}  {t:<45}{str(args):<30}"
            )  # print
        save.extend(
            x % i for x in ([f] if isinstance(f, int) else f) if x != -1
        )  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load a YOLOv8 model from a YAML file."""
    import re

    path = Path(path)
    if path.stem in (f"yolov{d}{x}6" for x in "nsmlx" for d in (5, 8)):
        new_stem = re.sub(r"(\d+)([nslmx])6(.+)?$", r"\1\2-p6\3", path.stem)
        LOGGER.warning(
            f"WARNING ⚠️ Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}."
        )
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(
        r"(\d+)([nslmx])(.+)?$", r"\1\3", str(path)
    )  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = check_yaml(unified_path, hard=False) or check_yaml(path)
    d = yaml_load(yaml_file)  # model dict
    d["scale"] = guess_model_scale(path)
    d["yaml_file"] = str(path)
    return d


def guess_model_scale(model_path):
    """
    Takes a path to a YOLO model's YAML file as input and extracts the size character of the model's scale. The function
    uses regular expression matching to find the pattern of the model scale in the YAML file name, which is denoted by
    n, s, m, l, or x. The function returns the size character of the model scale as a string.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale, which can be n, s, m, l, or x.
    """
    with contextlib.suppress(AttributeError):
        import re

        return re.search(r"yolov\d+([nslmx])", Path(model_path).stem).group(
            1
        )  # n, s, m, l, or x
    return ""


def guess_model_task(model):
    """
    Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (nn.Module | dict): PyTorch model or model configuration in YAML format.

    Returns:
        (str): Task of the model ('detect', 'segment', 'classify', 'pose').

    Raises:
        SyntaxError: If the task of the model could not be determined.
    """

    def cfg2task(cfg):
        """Guess from YAML dictionary."""
        m = cfg["head"][-1][-2].lower()  # output module name
        if m in ("classify", "classifier", "cls", "fc"):
            return "classify"
        if m == "detect":
            return "detect"
        if m == "segment":
            return "segment"
        if m == "pose":
            return "pose"
        if m == "obb":
            return "obb"
        return None

    # Guess from model cfg
    if isinstance(model, dict):
        with contextlib.suppress(Exception):
            task = cfg2task(model)
            if task:
                return task

    # Guess from PyTorch model
    if isinstance(model, nn.Module):  # PyTorch model
        wrapped_model = model
        for _ in range(3):
            args = getattr(wrapped_model, "args", None)
            if isinstance(args, dict) and args.get("task"):
                return str(args["task"])

            yaml_config = getattr(wrapped_model, "yaml", None)
            if isinstance(yaml_config, dict):
                with contextlib.suppress(Exception):
                    task = cfg2task(yaml_config)
                    if task:
                        return task

            wrapped_model = getattr(wrapped_model, "model", None)
            if wrapped_model is None:
                break

        for m in model.modules():
            if isinstance(m, Segment):
                return "segment"
            if isinstance(m, Classify):
                return "classify"
            if isinstance(m, Pose):
                return "pose"
            if isinstance(m, OBB):
                return "obb"
            if isinstance(m, (Detect, WorldDetect)):
                return "detect"

    # Guess from model filename
    if isinstance(model, (str, Path)):
        model = Path(model)
        if "-seg" in model.stem or "segment" in model.parts:
            return "segment"
        if "-cls" in model.stem or "classify" in model.parts:
            return "classify"
        if "-pose" in model.stem or "pose" in model.parts:
            return "pose"
        if "-obb" in model.stem or "obb" in model.parts:
            return "obb"
        if "detect" in model.parts:
            return "detect"

    # Unable to determine task from model
    LOGGER.warning(
        "WARNING ⚠️ Unable to automatically guess model task, assuming 'task=detect'. "
        "Explicitly define task for your model, i.e. 'task=detect', 'segment', 'classify','pose' or 'obb'."
    )
    return "detect"  # assume detect


# ✅ P2 修复：简化Import final migrated model classes
# 移除复杂的动态基类替换，直接从模块化文件导入
# 这些类已在各自的文件中正确继承 DetectionModel

# 导入 DetectionModel（所有检测类的基类）
if DetectionModel is None:
    from yolov8.models.yolov8.detect import DetectionModel

# 导入其他模型类（已经正确继承 DetectionModel）
current_module = sys.modules[__name__]

# 按需从模块化文件导入，使用条件检查确保向后兼容
if ClassificationModel is None or (
    hasattr(ClassificationModel, "__module__")
    and "yolov8.classify" not in ClassificationModel.__module__
):
    from yolov8.models.yolov8.classify import (
        ClassificationModel as _ClassificationModel,
    )

    current_module.__dict__["ClassificationModel"] = _ClassificationModel

if OBBModel is None or (
    hasattr(OBBModel, "__module__") and "yolov8.obb" not in OBBModel.__module__
):
    from yolov8.models.yolov8.obb import OBBModel as _OBBModel

    current_module.__dict__["OBBModel"] = _OBBModel

if RTDETRDetectionModel is None or (
    hasattr(RTDETRDetectionModel, "__module__")
    and "yolov8.rtdetr" not in RTDETRDetectionModel.__module__
):
    from yolov8.models.yolov8.rtdetr import (
        RTDETRDetectionModel as _RTDETRDetectionModel,
    )

    current_module.__dict__["RTDETRDetectionModel"] = _RTDETRDetectionModel

if WorldModel is None or (
    hasattr(WorldModel, "__module__") and "yolov8.world" not in WorldModel.__module__
):
    from yolov8.models.yolov8.world import WorldModel as _WorldModel

    current_module.__dict__["WorldModel"] = _WorldModel

if YOLOv10DetectionModel is None or (
    hasattr(YOLOv10DetectionModel, "__module__")
    and "yolov8.yolov10" not in YOLOv10DetectionModel.__module__
):
    from yolov8.models.yolov8.yolov10 import (
        YOLOv10DetectionModel as _YOLOv10DetectionModel,
    )

    current_module.__dict__["YOLOv10DetectionModel"] = _YOLOv10DetectionModel
