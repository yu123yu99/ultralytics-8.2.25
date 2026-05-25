"""Ops governance knowledge base implementations."""
from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub_records import OpsKnowledgeArticle


def _refresh_ops_knowledge_base_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsKnowledgeArticle]:
    root = _hub._get_project_root(project_root)
    now_text = _hub._now_text()
    articles: list[OpsKnowledgeArticle] = []

    def add(
        category: str,
        issue_type: str,
        title: str,
        symptoms: list[str],
        causes: list[str],
        steps: list[str],
        tags: list[str] | None = None,
        refs: list[str] | None = None,
    ) -> None:
        article_id = f"ops_kb_{_hub._sha1_text('|'.join([category, issue_type, title]))[:16]}"
        articles.append(
            OpsKnowledgeArticle(
                article_id=article_id,
                updated_at=now_text,
                category=category,
                issue_type=issue_type,
                title=title,
                symptoms=symptoms,
                causes=causes,
                steps=steps,
                related_actions=["安全阀预演", "创建工单", "打开关联报告"],
                source_refs=list(refs or []),
                tags=list(tags or []),
            )
        )

    add(
        "SQLite",
        "慢查询",
        "SQLite 搜索变慢或慢查询增多",
        ["全局搜索耗时升高", "慢查询记录连续出现"],
        ["搜索范围过大", "长期运行后索引膨胀", "缺少模块或时间筛选"],
        ["先按模块、状态、时间缩小搜索范围", "运行 SQLite 索引健康分析", "通过安全阀执行索引自修复和 VACUUM"],
        ["SQLite", "慢查询", "索引"],
    )
    add(
        "审批",
        "SLA超时",
        "配置审批超时或复盘未完成",
        ["审批 SLA 提醒出现", "审批已批准但执行复盘为空"],
        ["现场变更未闭环", "审批单没有及时处理"],
        ["进入配置审批详情页", "补充执行复盘或驳回原因", "必要时转处置工单"],
        ["审批", "SLA", "复盘"],
    )
    add(
        "摄像头",
        "模型路径缺失",
        "摄像头绑定模型不存在",
        ["摄像头策略显示模型缺失", "推理启动失败"],
        ["模型文件被移动或未放入统一模型目录", "策略仍引用旧路径"],
        ["把模型放入 yolov8/weights", "进入摄像头策略页重新选择模型", "运行现场问题快速修复扫描"],
        ["摄像头", "模型路径"],
    )
    add(
        "日志",
        "运行异常",
        "GUI、训练或推理日志异常归类",
        ["日志异常报告出现", "运行守护中心持续报警"],
        ["资源不足", "配置路径错误", "权限或端口冲突"],
        ["查看日志异常报告", "运行一键实机自检", "按建议创建处置工单并复盘"],
        ["日志", "运行守护"],
    )
    add(
        "归档",
        "冷数据恢复",
        "冷数据恢复到临时查看区",
        ["历史台账已归档", "需要查看旧报告或旧事件"],
        ["ops_center 长期运行后启用了冷热分层", "在线热层不再直接展示旧文件"],
        ["先执行冷数据恢复预览", "只恢复到临时查看区", "核对后再决定是否人工迁移"],
        ["归档", "冷数据"],
    )
    for issue in _hub.detect_ops_quick_fix_issues(project_root=root)[:30]:
        add(
            issue.category,
            issue.severity,
            issue.title,
            [issue.summary],
            ["现场治理扫描命中该问题"],
            [issue.suggestion or "进入相关页面处理", "必要时通过消息收件箱转工单"],
            [issue.category, issue.severity],
            [issue.reference_path] if issue.reference_path else [],
        )
    for report in _hub.list_log_anomaly_reports(project_root=root, limit=20):
        category = str(getattr(report, "top_category", "") or getattr(report, "category", "") or "日志异常")
        add(
            "日志",
            category,
            f"日志异常处理：{category}",
            [str(getattr(report, "summary", "") or "日志异常报告命中")],
            ["日志分类器识别出异常模式"],
            ["打开日志异常报告", "按摄像头、模型、资源、权限维度排查", "将高风险项转为工单"],
            ["日志异常", category],
            [str(getattr(report, "markdown_path", "") or getattr(report, "report_path", "") or "")],
        )
    rows = [asdict(item) for item in articles]
    _hub._write_list_payload(_hub._ops_governance_path(root), "ops_knowledge_articles", rows[:240])
    return articles


def _list_ops_knowledge_articles_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsKnowledgeArticle]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "ops_knowledge_articles",
        OpsKnowledgeArticle,
    )
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def _search_ops_knowledge_base_impl(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    category: str = "",
    issue_type: str = "",
    limit: int = 20,
) -> list[OpsKnowledgeArticle]:
    root = _hub._get_project_root(project_root)
    records = _list_ops_knowledge_articles_impl(project_root=root)
    if not records:
        records = _refresh_ops_knowledge_base_impl(project_root=root)
    query_text = str(query or "").strip().lower()
    category_text = str(category or "").strip()
    issue_text = str(issue_type or "").strip()
    scored: list[tuple[int, OpsKnowledgeArticle]] = []
    for item in records:
        if category_text and category_text not in {"全部", "all"} and item.category != category_text:
            continue
        if issue_text and issue_text not in {"全部", "all"} and item.issue_type != issue_text:
            continue
        haystack = " ".join(
            [
                item.category,
                item.issue_type,
                item.title,
                " ".join(item.symptoms),
                " ".join(item.causes),
                " ".join(item.steps),
                " ".join(item.tags),
            ]
        ).lower()
        if query_text and query_text not in haystack:
            continue
        score = 10 if query_text and query_text in item.title.lower() else 1
        scored.append((score, item))
    return [
        item
        for _, item in sorted(scored, key=lambda kv: (kv[0], kv[1].updated_at), reverse=True)[: max(1, int(limit or 20))]
    ]


def _resolve_ops_knowledge_for_issue_impl(
    issue_text: str,
    *,
    project_root: str | Path | None = None,
    category: str = "",
) -> OpsKnowledgeArticle | None:
    results = _search_ops_knowledge_base_impl(issue_text, project_root=project_root, category=category, limit=1)
    if not results and issue_text:
        root = _hub._get_project_root(project_root)
        records = _list_ops_knowledge_articles_impl(project_root=root) or _refresh_ops_knowledge_base_impl(project_root=root)
        tokens = [token for token in re.split(r"[\s,，。；、/]+", str(issue_text or "")) if token]
        if not tokens:
            tokens = [str(issue_text)]
        for keyword in ("摄像头", "模型", "缺失", "不存在", "SQLite", "慢查询", "审批", "SLA", "日志", "冷数据"):
            if keyword in str(issue_text) and keyword not in tokens:
                tokens.append(keyword)
        scored: list[tuple[int, OpsKnowledgeArticle]] = []
        for item in records:
            if category and item.category != category:
                continue
            haystack = " ".join(
                [item.category, item.issue_type, item.title, " ".join(item.symptoms), " ".join(item.steps), " ".join(item.tags)]
            )
            score = sum(1 for token in tokens if token and token in haystack)
            if score:
                scored.append((score, item))
        if scored:
            results = [item for _, item in sorted(scored, key=lambda kv: kv[0], reverse=True)[:1]]
    if not results:
        return None
    article = results[0]
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "ops_knowledge_articles")
    for row in rows:
        if isinstance(row, dict) and str(row.get("article_id", "")) == article.article_id:
            row["use_count"] = int(row.get("use_count", 0) or 0) + 1
            row["last_used_at"] = _hub._now_text()
            break
    _hub._write_list_payload(_hub._ops_governance_path(root), "ops_knowledge_articles", rows[:240])
    return article
