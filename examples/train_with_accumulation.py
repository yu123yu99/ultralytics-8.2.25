"""
梯度累积训练示例
展示如何使用GradientAccumulator进行完整的训练
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from yolov8.core.gradient_accumulation import GradientAccumulator  # noqa: E402
from yolov8.utils.config_validator import load_config  # noqa: E402
from yolov8.utils.standardized_logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def train_with_gradient_accumulation():
    """
    使用梯度累积进行训练的完整示例

    适用场景：
    - 显存不足，无法使用大batch size
    - 模拟大batch训练效果
    - 单GPU训练优化
    """
    # 加载配置
    config = load_config()

    # 从配置读取参数
    accumulation_steps = config.get("training.gradient_accumulation_steps", default=4)
    batch_size = config.get("training.batch", default=8)
    epochs = config.get("training.epochs", default=100)

    logger.info("=" * 60)
    logger.info("梯度累积训练示例")
    logger.info("=" * 60)
    logger.info(f"批大小: {batch_size}")
    logger.info(f"累积步数: {accumulation_steps}")
    logger.info(f"有效批大小: {batch_size * accumulation_steps}")
    logger.info(f"训练轮数: {epochs}")
    logger.info("=" * 60)

    # 1. 加载模型
    from ultralytics import YOLO

    model_path = config.get("paths.model_dir", default="models") + "/yolov8n.pt"
    model = YOLO(model_path)

    # 获取PyTorch模型和优化器
    # 注意：这需要访问ultralytics内部结构
    try:
        # ultralytics模型的内部结构
        trainer = model.trainer
        if trainer is None:
            logger.error("需要先调用model.train()初始化trainer")
            logger.info("💡 建议：使用标准训练流程 + 配置文件中的mixed_precision")
            return

        pytorch_model = trainer.model
        optimizer = trainer.optimizer
    except Exception as e:
        logger.error(f"无法访问模型和优化器: {e}")
        logger.info("💡 此示例需要ultralytics内部API，建议使用配置文件方式")
        return

    # 2. 创建梯度累积器
    accumulator = GradientAccumulator(
        model=pytorch_model,
        optimizer=optimizer,
        accumulation_steps=accumulation_steps,
        normalize_loss=True,  # 自动归一化损失
    )

    logger.info(
        f"✅ {accumulator.__class__.__name__}已创建：{accumulation_steps}步累积"
    )

    # 3. 训练循环示例（伪代码）
    logger.info("\n训练循环示例：")
    logger.info("""
    for epoch in range(epochs):
        for batch_idx, (images, targets) in enumerate(dataloader):
            # 前向传播
            loss = model(images, targets)
            
            # 累积梯度
            should_update = accumulator.accumulate_gradients(loss)
            
            # 每accumulation_steps步更新一次
            if should_update:
                accumulator.optimizer_step()
                accumulator.zero_grad()
    """)

    logger.info("\n📝 注意事项：")
    logger.info("1. 实际batch size = 配置的batch * accumulation_steps")
    logger.info("2. 显存占用 = 单个batch的显存")
    logger.info("3. 训练效果接近大batch训练")
    logger.info("4. 训练时间会略有增加（累积开销）")

    logger.info("\n✅ 示例完成！")
    logger.info("💡 实际使用时，建议使用配置文件中的 mixed_precision 配置")
    logger.info("   这样可以获得自动混合精度训练的加速效果")


def simple_usage_example():
    """简化的使用示例"""
    print("\n" + "=" * 60)
    print("简化使用示例")
    print("=" * 60)

    print("""
# 方式1：使用配置文件（推荐）
# config.yaml:
training:
  batch: 8
  gradient_accumulation_steps: 4
  mixed_precision:
    enabled: true

# 然后正常训练：
python main.py train

# 当前版本会显示提示信息告诉你如何使用梯度累积


# 方式2：手动使用（高级）
from yolov8.core.gradient_accumulation import GradientAccumulator

accumulator = GradientAccumulator(
    model=your_model,
    optimizer=your_optimizer,
    accumulation_steps=4
)

for batch in dataloader:
    loss = compute_loss(batch)
    should_update = accumulator.accumulate_gradients(loss)
    
    if should_update:
        accumulator.optimizer_step()
        accumulator.zero_grad()


# 方式3：分布式训练（多GPU）
from yolov8.core.distributed_gradient_accumulation import (
    setup_distributed_training,
    DistributedGradientAccumulator
)

setup_distributed_training(rank, world_size)

accumulator = DistributedGradientAccumulator(
    model=your_model,
    optimizer=your_optimizer,
    accumulation_steps=4,
    world_size=world_size
)

# 使用方法同上
    """)
    print("=" * 60)


if __name__ == "__main__":
    print(__doc__)

    # 显示简化示例
    simple_usage_example()

    # 运行完整示例（需要有效的环境）
    print("\n是否运行完整训练示例？(需要ultralytics环境)")
    print("如需运行，请取消下面的注释：")
    print("# train_with_gradient_accumulation()")

    print("\n✅ 示例脚本运行完成")
    print("💡 更多信息请查看文档：")
    print("   - followup_guide.md")
    print("   - continuous_integration_walkthrough.md")
