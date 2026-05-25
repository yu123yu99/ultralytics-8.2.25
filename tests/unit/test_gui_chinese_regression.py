from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


KNOWN_ENGLISH_UI_REGRESSIONS = {
    "yolov8/gui/widgets/train_page.py": (
        "Please select a dataset YAML first.",
        "Dataset file does not exist:",
        "Weights file does not exist:",
        "Requesting training stop...",
        "Training error:",
        "Status:",
        "Stop Training",
        "Start Training",
    ),
    "yolov8/gui/widgets/train_page_sections.py": (
        "Not selected",
        "Select YAML...",
        "Choose a YOLO data.yaml file",
        "Select weights...",
        "Choose pretrained weights",
        "Hyperparameters from config.yaml",
        "Resume from checkpoint",
        "Training Control",
        "Training Management",
        "Training log",
    ),
    "yolov8/gui/widgets/protocol_hub_page.py": (
        "Connecting to Modbus slave...",
        "Please connect to a Modbus slave first.",
        "Write values must be integers separated by commas.",
        "Write value is empty.",
        "Please connect to a broker first.",
        "Payload is not valid JSON",
        "Connection failed",
        "Disconnected",
        "Subscribed:",
        "Unsubscribed:",
    ),
    "yolov8/gui/widgets/protocol_hub_page_sections.py": (
        "Industrial Protocol Hub",
        "MQTT Bus",
        "Modbus-TCP register IO",
    ),
    "yolov8/gui/widgets/protocol_hub_page_tabs.py": (
        "Client ID:",
        "Topic:",
        "已订阅 Topic",
    ),
    "yolov8/gui/widgets/dataset_page.py": (
        "(no dataset generator scripts found)",
        "类别分布 Top",
    ),
    "yolov8/gui/widgets/production_dashboard_page.py": (
        "今日告警 Top 类别",
    ),
    "yolov8/gui/widgets/alert_rule_dialog.py": (
        "MQTT Topic:",
        "MQTT Payload:",
        "alert/trigger",
    ),
    "yolov8/gui/widgets/alert_rule_panels.py": (
        "Conf:",
    ),
    "yolov8/gui/widgets/cluster_page_sections.py": (
        "Conf:",
    ),
    "yolov8/gui/widgets/incremental_train_page_helpers.py": (
        "Initializing incremental trainer",
        "Training parameters",
        "Incremental training finished",
        "all layers trainable",
        "forgetting alerts=",
    ),
    "yolov8/gui/widgets/train_page_helpers.py": (
        "(Resume)",
    ),
}


def test_known_gui_english_text_does_not_regress():
    hits: list[str] = []

    for relative_path, forbidden_terms in KNOWN_ENGLISH_UI_REGRESSIONS.items():
        path = PROJECT_ROOT / relative_path
        text = path.read_text(encoding="utf-8")
        for term in forbidden_terms:
            if term in text:
                hits.append(f"{relative_path}: {term}")

    assert hits == []


def test_gui_widget_sources_have_no_question_mark_mojibake_blocks():
    hits: list[str] = []

    for path in (PROJECT_ROOT / "yolov8" / "gui" / "widgets").glob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "???" in line:
                hits.append(f"{path.relative_to(PROJECT_ROOT)}:{lineno}: {line.strip()}")

    assert hits == []
