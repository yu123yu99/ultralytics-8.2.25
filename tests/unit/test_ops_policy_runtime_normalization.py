from yolov8.utils import ops_policy_runtime


MOJIBAKE_MARKERS = (
    "鏀",
    "宸",
    "浠",
    "鍚",
    "绔",
    "椋",
    "妯",
    "寰",
    "澶",
    "璧",
    "娴?",
    "浣?",
)


def test_ops_policy_runtime_normalization_tables_are_readable_chinese():
    mappings = (
        ops_policy_runtime._OPS_POLICY_SOURCE_NORMALIZATION,
        ops_policy_runtime._OPS_POLICY_ACTION_NORMALIZATION,
        ops_policy_runtime._OPS_POLICY_KEYWORD_NORMALIZATION,
    )

    for mapping in mappings:
        for key, value in mapping.items():
            assert "??" not in key
            assert "??" not in value
            assert not any(marker in key for marker in MOJIBAKE_MARKERS)
            assert not any(marker in value for marker in MOJIBAKE_MARKERS)


def test_ops_policy_runtime_normalizes_common_aliases():
    assert ops_policy_runtime._normalize_ops_policy_source_type("消息中心") == "收件箱"
    assert ops_policy_runtime._normalize_ops_policy_source_type("健康预警") == "健康预测"
    assert ops_policy_runtime._normalize_ops_policy_source_type("批处理失败") == "批量任务失败"
    assert ops_policy_runtime._normalize_ops_policy_source_type("模型上线观察") == "上线观察"

    assert ops_policy_runtime._normalize_ops_policy_action_name("创建巡检任务") == "生成巡检任务"
    assert ops_policy_runtime._normalize_ops_policy_action_name("暂停同步") == "暂停站点同步"
    assert ops_policy_runtime._normalize_ops_policy_action_name("催办消息") == "催办收件箱"
    assert ops_policy_runtime._normalize_ops_policy_action_name("周报备注") == "记录周报备注"

    assert ops_policy_runtime._normalize_ops_policy_keyword("告警增加") == "告警上升"
    assert ops_policy_runtime._normalize_ops_policy_keyword("风险高") == "高风险"
