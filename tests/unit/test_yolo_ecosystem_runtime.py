from pathlib import Path
import subprocess

import yolov8.utils.yolo_ecosystem_runtime as ecosystem_runtime_module
from yolov8.utils.yolo_ecosystem_runtime import (
    discover_ecosystem_runtime,
    install_ecosystem_runtime,
)


def test_discover_ecosystem_runtime_from_configured_dir(tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    info = discover_ecosystem_runtime("yolox", config=_Config())

    assert info.available is True
    assert info.can_train is True
    assert info.can_val is True
    assert Path(info.train_entry).name == "train.py"
    assert Path(info.val_entry).name == "eval.py"


def test_discover_ecosystem_runtime_resolves_relative_config_path_from_config_file(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    runtime_dir = project_root / "ecosystem_runtimes" / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (project_root / "config.yaml").write_text("ecosystem_runtime: {}\n", encoding="utf-8")
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    class _Config:
        config_path = project_root / "config.yaml"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return "ecosystem_runtimes/yolox"
            return default

    info = discover_ecosystem_runtime("yolox", config=_Config())

    assert info.available is True
    assert Path(info.root_dir) == runtime_dir.resolve()


def test_install_ecosystem_runtime_clones_repo_and_persists_config(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolor"
    command_log = []

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append((tuple(command), str(cwd)))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "train.py").write_text("print('train')\n", encoding="utf-8")
        (install_root / "test.py").write_text("print('eval')\n", encoding="utf-8")
        if on_step is not None:
            on_step("fake clone ok")
        return "ok"

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime(
        "yolor",
        config=_Config(),
        project_root=tmp_path,
    )

    assert result.success is True
    assert result.runtime_ready is True
    assert saved["ecosystem_runtime.yolor.root"] == "ecosystem_runtimes/yolor"
    assert saved["_saved"] is True
    assert command_log[0][0][:3] == ("git", "clone", "--depth")


def test_persist_ecosystem_runtime_writes_relative_root_to_yaml(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("training:\n  name: demo\n", encoding="utf-8")
    runtime_dir = tmp_path / "ecosystem_runtimes" / "yolox"

    ecosystem_runtime_module._persist_runtime_dir(
        "yolox",
        str(runtime_dir),
        project_root=tmp_path,
    )

    text = config_path.read_text(encoding="utf-8")
    assert "ecosystem_runtime:" in text
    assert "root: ecosystem_runtimes/yolox" in text


def test_discover_ppyoloe_runtime_requires_paddle_dependency(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(ecosystem_runtime_module, "find_spec", lambda name: None)

    info = discover_ecosystem_runtime("ppyoloe", config=_Config())

    assert info.available is False
    assert "paddle" in info.missing_reason.lower()


def test_discover_ppyoloe_runtime_keeps_export_python_from_config(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "ppyoloe"
    export_python = tmp_path / "ppyoloe_export_env" / "python.exe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    export_python.parent.mkdir(parents=True)
    export_python.write_text("", encoding="utf-8")
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            if key == "ecosystem_runtime.ppyoloe.export_python":
                return str(export_python)
            return default

    monkeypatch.setattr(ecosystem_runtime_module, "find_spec", lambda name: None)

    info = discover_ecosystem_runtime("ppyoloe", config=_Config())

    assert info.export_python == str(export_python.resolve())


def test_discover_darknet_runtime_supports_built_binary_under_build_tree(tmp_path):
    runtime_dir = tmp_path / "yolov4"
    binary = runtime_dir / "build" / "darknet" / "x64" / "darknet.exe"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("fake-binary", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov4.root":
                return str(runtime_dir)
            return default

    info = discover_ecosystem_runtime("yolov4", config=_Config())

    assert info.available is True
    assert info.train_entry.endswith("darknet.exe")


def test_discover_darknet_runtime_reports_missing_binary_after_clone(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov3"
    (runtime_dir / "build" / "darknet").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ecosystem_runtime_module, "_resolve_darknet_msbuild", lambda: (None, False))

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov3.root":
                return str(runtime_dir)
            return default

    info = discover_ecosystem_runtime("yolov3", config=_Config())

    assert info.available is False
    assert "MSBuild" in info.missing_reason


def test_discover_yolor_runtime_applies_compatibility_patch(tmp_path):
    runtime_dir = tmp_path / "yolor"
    utils_dir = runtime_dir / "utils"
    utils_dir.mkdir(parents=True)
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('eval')\n", encoding="utf-8")
    (utils_dir / "datasets.py").write_text("x.astype(np.int)\n", encoding="utf-8")
    (utils_dir / "general.py").write_text("y.astype(np.int)\n", encoding="utf-8")
    (utils_dir / "loss.py").write_text(
        "indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolor.root":
                return str(runtime_dir)
            return default

    info = discover_ecosystem_runtime("yolor", config=_Config())

    assert info.available is True
    assert ".astype(int)" in (utils_dir / "datasets.py").read_text(encoding="utf-8")
    assert ".astype(int)" in (utils_dir / "general.py").read_text(encoding="utf-8")
    loss_text = (utils_dir / "loss.py").read_text(encoding="utf-8")
    assert "max_gj = int(gain[3].item() - 1)" in loss_text
    assert "max_gi = int(gain[2].item() - 1)" in loss_text


def test_retarget_darknet_windows_sdk_updates_vcxproj(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov3"
    build_dir = runtime_dir / "build" / "darknet"
    build_dir.mkdir(parents=True)
    project = build_dir / "darknet_no_gpu.vcxproj"
    project.write_text(
        "<Project><PropertyGroup><WindowsTargetPlatformVersion>8.1</WindowsTargetPlatformVersion></PropertyGroup></Project>",
        encoding="utf-8",
    )

    monkeypatch.setattr(ecosystem_runtime_module, "_detect_latest_windows_sdk_version", lambda: "10.0.26100.0")

    result = ecosystem_runtime_module._retarget_darknet_windows_sdk(runtime_dir)

    assert result == "10.0.26100.0"
    assert "10.0.26100.0" in project.read_text(encoding="utf-8")


def test_retarget_darknet_platform_toolset_updates_vcxproj(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov3"
    build_dir = runtime_dir / "build" / "darknet"
    build_dir.mkdir(parents=True)
    project = build_dir / "darknet_no_gpu.vcxproj"
    project.write_text(
        "<Project><PropertyGroup><PlatformToolset>v140</PlatformToolset></PropertyGroup></Project>",
        encoding="utf-8",
    )

    monkeypatch.setattr(ecosystem_runtime_module, "_detect_latest_platform_toolset", lambda msbuild_path: "v145")

    result = ecosystem_runtime_module._retarget_darknet_platform_toolset(runtime_dir, tmp_path / "MSBuild.exe")

    assert result == "v145"
    assert "v145" in project.read_text(encoding="utf-8")


def test_candidate_msbuild_paths_can_use_env_path(tmp_path, monkeypatch):
    msbuild = tmp_path / "tools" / "MSBuild.exe"
    msbuild.parent.mkdir(parents=True)
    msbuild.write_text("fake-msbuild", encoding="utf-8")

    monkeypatch.setenv("YOLO_DARKNET_MSBUILD_PATHS", str(msbuild))
    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: None)

    candidates = ecosystem_runtime_module._candidate_msbuild_paths()

    assert candidates[0] == msbuild
    assert msbuild in candidates


def test_detect_latest_windows_sdk_version_can_use_env_include_root(tmp_path, monkeypatch):
    include_root = tmp_path / "Windows Kits" / "10" / "Include"
    (include_root / "10.0.19041.0").mkdir(parents=True)
    (include_root / "10.0.26100.0").mkdir()

    monkeypatch.setenv("YOLO_WINDOWS_SDK_INCLUDE_ROOTS", str(include_root))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)

    assert ecosystem_runtime_module._detect_latest_windows_sdk_version() == "10.0.26100.0"


def test_patch_darknet_no_gpu_project_for_headless_build_removes_opencv(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov3"
    build_dir = runtime_dir / "build" / "darknet"
    build_dir.mkdir(parents=True)
    project = build_dir / "darknet_no_gpu.vcxproj"
    system_drive = "X:"
    monkeypatch.setenv("SystemDrive", system_drive)
    legacy_opencv_root = f"{system_drive}\\opencv_3.0\\opencv\\build"
    project.write_text(
        (
            "<Project>"
            "<ItemDefinitionGroup>"
            "<ClCompile><PreprocessorDefinitions>OPENCV;WIN32;NDEBUG;</PreprocessorDefinitions>"
            f"<AdditionalIncludeDirectories>$(OPENCV_DIR)\\include;{legacy_opencv_root}\\include;..\\..\\include;..\\..\\3rdparty\\pthreads\\include;%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories>"
            "</ClCompile>"
            f"<Link><AdditionalLibraryDirectories>$(OPENCV_DIR)\\x64\\vc15\\lib;$(OPENCV_DIR)\\x64\\vc14\\lib;{legacy_opencv_root}\\x64\\vc14\\lib;..\\..\\3rdparty\\pthreads\\lib;</AdditionalLibraryDirectories></Link>"
            "</ItemDefinitionGroup>"
            '<ItemGroup><ClCompile Include="..\\..\\src\\getopt.c" /></ItemGroup>'
            "</Project>"
        ),
        encoding="utf-8",
    )

    patched = ecosystem_runtime_module._patch_darknet_no_gpu_project_for_headless_build(runtime_dir)

    assert patched is True
    text = project.read_text(encoding="utf-8")
    assert "OPENCV;" not in text
    assert "$(OPENCV_DIR)\\include;" not in text
    assert f"{legacy_opencv_root}\\include;" not in text
    assert "$(OPENCV_DIR)\\x64\\vc15\\lib;" not in text
    assert "..\\..\\3rdparty\\getopt\\getopt.c" in text
    assert "..\\..\\3rdparty\\getopt;" in text


def test_discover_yolo_nas_runtime_reuses_installed_python_package(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolo_nas"
    runtime_dir.mkdir(parents=True)
    monkeypatch.delenv("YOLONAS_PYTHON", raising=False)

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolo_nas.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(
        ecosystem_runtime_module,
        "find_spec",
        lambda name: object() if name == "super_gradients" else None,
    )

    info = discover_ecosystem_runtime("yolo_nas", config=_Config())

    assert info.available is True
    assert info.root_dir == str(runtime_dir.resolve())
    assert info.train_entry == "super_gradients.train_from_recipe"
    assert info.val_entry == "super_gradients.evaluate_checkpoint"
    assert info.python_executable == ecosystem_runtime_module.sys.executable


def test_discover_yolo_nas_runtime_uses_configured_python(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolo_nas"
    runtime_dir.mkdir(parents=True)
    python_executable = tmp_path / "yolonas_env" / "python.exe"
    python_executable.parent.mkdir(parents=True)
    python_executable.write_bytes(b"python")
    observed = {}

    class _Config:
        def get(self, key: str, default=None):
            values = {
                "ecosystem_runtime.yolo_nas.root": str(runtime_dir),
                "ecosystem_runtime.yolo_nas.python_executable": str(python_executable),
                "ecosystem_runtime.yolo_nas.probe_timeout_sec": 12.0,
            }
            return values.get(key, default)

    def fake_probe(executable, module_name, *, timeout_sec):
        observed.update(
            executable=executable,
            module_name=module_name,
            timeout_sec=timeout_sec,
        )
        return True, ""

    monkeypatch.setattr(ecosystem_runtime_module, "probe_python_module", fake_probe)
    monkeypatch.setattr(ecosystem_runtime_module, "find_spec", lambda _name: None)

    info = discover_ecosystem_runtime("yolo_nas", config=_Config())

    assert info.available is True
    assert info.python_executable == str(python_executable.resolve())
    assert observed == {
        "executable": str(python_executable.resolve()),
        "module_name": "super_gradients",
        "timeout_sec": 12.0,
    }


def test_install_ppyoloe_runtime_attempts_python_dependencies(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "ppyoloe"
    command_log = []

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append(tuple(command))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "tools").mkdir(exist_ok=True)
        (install_root / "configs" / "ppyoloe").mkdir(parents=True, exist_ok=True)
        (install_root / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
        (install_root / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
        (install_root / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
            "_BASE_: []\n",
            encoding="utf-8",
        )
        return "ok"

    def fake_find_spec(name: str):
        if name == "paddle":
            return object()
        return None

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(ecosystem_runtime_module, "find_spec", fake_find_spec)

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime(
        "ppyoloe",
        config=_Config(),
        project_root=tmp_path,
        install_requirements=True,
    )

    assert result.success is True
    assert saved["ecosystem_runtime.ppyoloe.root"] == "ecosystem_runtimes/ppyoloe"
    assert any(command[:3] == ("git", "clone", "--depth") for command in command_log)
    assert any(
        command[:4] == (ecosystem_runtime_module.sys.executable, "-m", "pip", "install") for command in command_log
    )


def test_install_yolo_nas_runtime_runs_editable_install_and_persists_config(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolo_nas"
    python_executable = tmp_path / "yolonas_env" / "python.exe"
    python_executable.parent.mkdir(parents=True)
    python_executable.write_bytes(b"python")
    command_log = []
    state = {"super_gradients_ready": False}

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append(tuple(command))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "requirements.txt").write_text("pyyaml\n", encoding="utf-8")
        if "-e" in command:
            state["super_gradients_ready"] = True
        if on_step is not None:
            on_step("ok")
        return "ok"

    def fake_find_spec(name: str):
        if name == "super_gradients" and state["super_gradients_ready"]:
            return object()
        return None

    def fake_probe(executable, module_name, *, timeout_sec):
        assert executable == str(python_executable.resolve())
        assert module_name == "super_gradients"
        assert timeout_sec == 12.0
        return state["super_gradients_ready"], ""

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(ecosystem_runtime_module, "find_spec", fake_find_spec)
    monkeypatch.setattr(ecosystem_runtime_module, "probe_python_module", fake_probe)

    saved = {
        "ecosystem_runtime.yolo_nas.python_executable": str(python_executable),
        "ecosystem_runtime.yolo_nas.probe_timeout_sec": 12.0,
    }

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime(
        "yolo_nas",
        config=_Config(),
        project_root=tmp_path,
        install_requirements=True,
    )

    assert result.success is True
    assert result.runtime_ready is True
    assert saved["ecosystem_runtime.yolo_nas.root"] == "ecosystem_runtimes/yolo_nas"
    assert saved["_saved"] is True
    assert any(command[:3] == ("git", "clone", "--depth") for command in command_log)
    assert any(
        command[:4] == (str(python_executable.resolve()), "-m", "pip", "install") and "-e" in command
        for command in command_log
    )


def test_install_darknet_runtime_returns_clear_build_tools_message(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolov3"
    command_log = []

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append(tuple(command))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "build" / "darknet").mkdir(parents=True, exist_ok=True)
        return "ok"

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(
        ecosystem_runtime_module,
        "_ensure_darknet_binary",
        lambda target, family, on_step=None: (False, "缺少 Visual C++ Build Tools"),
    )

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime("yolov3", config=_Config(), project_root=tmp_path)

    assert result.success is False
    assert result.runtime_ready is False
    assert "Build Tools" in result.message
    assert saved["ecosystem_runtime.yolov3.root"] == "ecosystem_runtimes/yolov3"
    assert any(command[:3] == ("git", "clone", "--depth") for command in command_log)


def test_install_darknet_runtime_can_finish_when_binary_is_built(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolov4"
    command_log = []

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append(tuple(command))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "build" / "darknet" / "x64").mkdir(parents=True, exist_ok=True)
        return "ok"

    def fake_ensure_darknet_binary(target, family, on_step=None):
        binary = target / "build" / "darknet" / "x64" / "darknet.exe"
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text("fake-binary", encoding="utf-8")
        return True, "已自动构建出 darknet.exe"

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(ecosystem_runtime_module, "_ensure_darknet_binary", fake_ensure_darknet_binary)

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime("yolov4", config=_Config(), project_root=tmp_path)

    assert result.success is True
    assert result.runtime_ready is True
    assert saved["ecosystem_runtime.yolov4.root"] == "ecosystem_runtimes/yolov4"
    assert any(command[:3] == ("git", "clone", "--depth") for command in command_log)


def test_install_darknet_runtime_retries_after_sdk_retarget(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolov3"
    command_log = []
    state = {"calls": 0}

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append(tuple(command))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        build_dir = install_root / "build" / "darknet" / "x64"
        build_dir.mkdir(parents=True, exist_ok=True)
        project = install_root / "build" / "darknet" / "darknet_no_gpu.vcxproj"
        project.parent.mkdir(parents=True, exist_ok=True)
        if not project.exists():
            project.write_text(
                "<Project><PropertyGroup><WindowsTargetPlatformVersion>8.1</WindowsTargetPlatformVersion></PropertyGroup></Project>",
                encoding="utf-8",
            )
        if len(command) and str(command[0]).lower().endswith("msbuild.exe"):
            state["calls"] += 1
            if state["calls"] == 1:
                raise subprocess.CalledProcessError(
                    1,
                    command,
                    output="",
                    stderr="error MSB8036: 找不到 Windows SDK 版本 8.1。",
                )
            (build_dir / "darknet.exe").write_text("fake-binary", encoding="utf-8")
        return "ok"

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(
        ecosystem_runtime_module,
        "_resolve_darknet_msbuild",
        lambda: (tmp_path / "MSBuild.exe", True),
    )
    monkeypatch.setattr(ecosystem_runtime_module, "_detect_latest_windows_sdk_version", lambda: "10.0.26100.0")

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime("yolov3", config=_Config(), project_root=tmp_path)

    assert result.success is True
    assert result.runtime_ready is True
    assert state["calls"] == 2
    project_text = (install_root / "build" / "darknet" / "darknet_no_gpu.vcxproj").read_text(encoding="utf-8")
    assert "10.0.26100.0" in project_text


def test_install_darknet_runtime_retries_after_toolset_retarget(tmp_path, monkeypatch):
    install_root = tmp_path / "ecosystem_runtimes" / "yolov4"
    state = {"calls": 0}

    def fake_run_capture(command, *, cwd, on_step=None):
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        build_dir = install_root / "build" / "darknet" / "x64"
        build_dir.mkdir(parents=True, exist_ok=True)
        project = install_root / "build" / "darknet" / "darknet_no_gpu.vcxproj"
        project.parent.mkdir(parents=True, exist_ok=True)
        if not project.exists():
            project.write_text(
                "<Project><PropertyGroup><PlatformToolset>v140</PlatformToolset></PropertyGroup></Project>",
                encoding="utf-8",
            )
        if len(command) and str(command[0]).lower().endswith("msbuild.exe"):
            state["calls"] += 1
            if state["calls"] == 1:
                raise subprocess.CalledProcessError(
                    1,
                    command,
                    output="",
                    stderr="error MSB8020: 无法找到 Visual Studio 2015 的生成工具(平台工具集 =“v140”)。",
                )
            (build_dir / "darknet.exe").write_text("fake-binary", encoding="utf-8")
        return "ok"

    monkeypatch.setattr(ecosystem_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(ecosystem_runtime_module, "_run_capture_command", fake_run_capture)
    monkeypatch.setattr(
        ecosystem_runtime_module,
        "_resolve_darknet_msbuild",
        lambda: (tmp_path / "MSBuild.exe", True),
    )
    monkeypatch.setattr(ecosystem_runtime_module, "_detect_latest_platform_toolset", lambda msbuild_path: "v145")

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_ecosystem_runtime("yolov4", config=_Config(), project_root=tmp_path)

    assert result.success is True
    assert result.runtime_ready is True
    assert state["calls"] == 2
    project_text = (install_root / "build" / "darknet" / "darknet_no_gpu.vcxproj").read_text(encoding="utf-8")
    assert "v145" in project_text


def test_patch_ppyoloe_runtime_compatibility_rewrites_auxhead_unpack(tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    target_file = runtime_dir / "ppdet" / "modeling" / "architectures" / "ppyoloe.py"
    target_file.parent.mkdir(parents=True)
    target_file.write_text(
        "\n".join(
            [
                "        else:",
                "            if self.post_process is not None:",
                "                bbox, bbox_num = self.post_process(",
                "                    yolo_head_outs, self.yolo_head.mask_anchors,",
                "                    self.inputs['im_shape'], self.inputs['scale_factor'])",
                "            else:",
                "                bbox, bbox_num = self.yolo_head.post_process(",
                "                    yolo_head_outs, self.inputs['scale_factor'])",
                "            output = {'bbox': bbox, 'bbox_num': bbox_num}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ecosystem_runtime_module._patch_ppyoloe_runtime_compatibility(runtime_dir)

    patched = target_file.read_text(encoding="utf-8")
    assert "post_out = self.yolo_head.post_process(" in patched
    assert "bbox, bbox_num = post_out[:2]" in patched


def test_patch_yolo_nas_runtime_compatibility_wraps_unsafe_issubclass(tmp_path):
    runtime_dir = tmp_path / "yolo_nas"
    registry_file = runtime_dir / "src" / "super_gradients" / "common" / "registry" / "albumentation.py"
    checkpoint_file = runtime_dir / "src" / "super_gradients" / "training" / "utils" / "checkpoint_utils.py"
    registry_file.parent.mkdir(parents=True)
    checkpoint_file.parent.mkdir(parents=True)
    registry_file.write_text(
        "\n".join(
            [
                "import importlib",
                "import inspect",
                "",
                "imported_albumentations_failure = None",
                "ALBUMENTATIONS_TRANSFORMS = {",
                "    name: cls for name, cls in inspect.getmembers(importlib.import_module('albumentations'), inspect.isclass) if issubclass(cls, BasicTransform)",
                "}",
                "ALBUMENTATIONS_COMP_TRANSFORMS = {",
                "    name: cls for name, cls in inspect.getmembers(importlib.import_module('albumentations.core.composition'), inspect.isclass) if issubclass(cls, BaseCompose)",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    checkpoint_file.write_text(
        "\n".join(
            [
                "def load_pretrained_weights(url):",
                '    unique_filename = url.split("https://sghub.deci.ai/models/")[1].replace("/", "_").replace(" ", "_")',
                "    return unique_filename",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ecosystem_runtime_module._patch_yolo_nas_runtime_compatibility(runtime_dir)

    registry_text = registry_file.read_text(encoding="utf-8")
    checkpoint_text = checkpoint_file.read_text(encoding="utf-8")
    assert "def _safe_issubclass(candidate, base_class) -> bool:" in registry_text
    assert "if _safe_issubclass(cls, BasicTransform)" in registry_text
    assert "if _safe_issubclass(cls, BaseCompose)" in registry_text
    assert 'if "https://sghub.deci.ai/models/" in url:' in checkpoint_text
    assert (
        'unique_filename = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1].replace(" ", "_") or "pretrained_weights.pth"'
        in checkpoint_text
    )
