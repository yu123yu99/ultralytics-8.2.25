# 配置热重载系统 API 文档

## 概述

配置热重载系统监听配置文件的变化并自动重新加载，无需重启应用程序，支持配置验证和回滚机制。

---

## 模块导入

```python
from yolov8.utils.config_hot_reload import ConfigHotReload, ConfigFileHandler
```

---

## ConfigHotReload (配置热重载管理器)

### 类定义

```python
class ConfigHotReload:
    def __init__(
        self,
        config_path: str,                          # 配置文件路径
        reload_callback: Callable,                 # 配置重载回调函数
        auto_start: bool = True,                   # 是否自动启动监听
        validation_func: Optional[Callable] = None  # 配置验证函数
    )
```

#### 参数
- `config_path`: 要监听的配置文件路径（YAML/JSON/INI等）
- `reload_callback`: 配置文件变化时调用的函数
- `auto_start`: 是否在初始化时自动启动监听器
- `validation_func`: 可选的验证函数，用于验证新配置的有效性

---

### 方法

#### 1. start()

启动配置文件监听。

```python
def start()
```

**示例**:
```python
hot_reload = ConfigHotReload('config.yaml', reload_config, auto_start=False)
hot_reload.start()
print("配置监听已启动")
```

---

#### 2. stop()

停止配置文件监听。

```python
def stop()
```

**示例**:
```python
hot_reload.stop()
print("配置监听已停止")
```

---

#### 3. 上下文管理器

支持使用`with`语句自动管理生命周期。

```python
with ConfigHotReload('config.yaml', reload_callback) as hot_reload:
    # 应用主循环
    run_application()
# 退出时自动停止监听
```

---

## ConfigFileHandler (文件变更处理器)

内部使用的文件系统事件处理器，一般不需要直接使用。

### 关键特性

- **MD5 Hash检测**: 通过计算文件hash判断内容是否真正变化
- **防抖机制**: 0.5秒内重复的文件修改事件只触发一次重载
- **异常处理**: 自动捕获重载过程中的异常

---

## 完整使用示例

### 示例1: 基础配置热重载

```python
from yolov8.utils.config_hot_reload import ConfigHotReload
from yolov8.utils.common_init import init_common_modules

def reload_config():
    \"\"\"重新加载配置\"\"\"
    # 重新初始化配置模块
    config, logger, path_helper = init_common_modules()
    
    print("配置已重载:")
    print(f\"  训练epochs: {config.get('training.epochs', default=100)}\")
    print(f\"  批大小: {config.get('training.batch', default=16)}\")
    print(f\"  学习率: {config.get('training.learning_rate', default=0.01)}\")

# 创建热重载管理器
hot_reload = ConfigHotReload(
    config_path='yolov8/config.yaml',
    reload_callback=reload_config,
    auto_start=True
)

print("应用正在运行...")
print("修改config.yaml将自动触发重载")
print("按 Ctrl+C 退出\\n")

try:
    # 应用主循环
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    hot_reload.stop()
    print("应用已停止")
```

---

### 示例2: 带配置验证的热重载

```python
import yaml
from pathlib import Path
from yolov8.utils.config_hot_reload import ConfigHotReload

def validate_config(config_path: Path) -> bool:
    \"\"\"
    验证配置文件的有效性
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        配置是否有效
    \"\"\"
    try:
        # 1. 解析YAML
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        # 2. 检查必要字段
        required_keys = ['training', 'model', 'data']
        for key in required_keys:
            if key not in config_data:
                print(f\"❌ 缺少必要配置项: {key}\")
                return False
        
        # 3. 验证数值范围
        if 'training' in config_data:
            epochs = config_data['training'].get('epochs', 0)
            if epochs <= 0 or epochs > 1000:
                print(f\"❌ epochs值无效: {epochs} (应在1-1000之间)\")
                return False
            
            batch_size = config_data['training'].get('batch', 0)
            if batch_size <= 0 or batch_size > 256:
                print(f\"❌ batch值无效: {batch_size} (应在1-256之间)\")
                return False
        
        # 4. 验证模型路径
        if 'model' in config_data:
            model_path = config_data['model'].get('path', '')
            if not Path(model_path).exists():
                print(f\"⚠️  警告: 模型路径不存在: {model_path}\")
                # 警告但不阻止重载
        
        print(\"✅ 配置验证通过\")
        return True
        
    except yaml.YAMLError as e:
        print(f\"❌ YAML解析错误: {e}\")
        return False
    except Exception as e:
        print(f\"❌ 配置验证失败: {e}\")
        return False

def reload_callback():
    \"\"\"配置重载回调\"\"\"
    print(\"→ 应用新配置...\")
    # 实际的重载逻辑
    from yolov8.utils.common_init import init_common_modules
    config, logger, path_helper = init_common_modules()
    print(\"✅ 配置重载完成\")

# 创建带验证的热重载
hot_reload = ConfigHotReload(
    config_path='config.yaml',
    reload_callback=reload_callback,
    validation_func=validate_config,  # 添加验证函数
    auto_start=True
)

# 应用运行...
```

**验证失败时的行为**:
- 配置文件被修改
- 系统检测到变化
- 调用`validation_func`验证新配置
- **验证失败** → 输出错误信息，**不执行**`reload_callback`，保持旧配置
- **验证成功** → 执行`reload_callback`，应用新配置

---

### 示例3: 使用上下文管理器

```python
from yolov8.utils.config_hot_reload import ConfigHotReload
import time

def my_reload_function():
    print(\"配置已更新！\")
    # 重新加载配置...

# 使用with语句自动管理
with ConfigHotReload('app_config.yaml', my_reload_function) as hot_reload:
    print(\"应用启动，配置监听已激活\")
    
    # 应用主循环
    for i in range(60):
        print(f\"运行中... {i+1}秒\")
        time.sleep(1)
    
    print(\"应用正常退出\")
# 退出with块时自动调用hot_reload.stop()
```

---

### 示例4: 多配置文件监听

```python
from yolov8.utils.config_hot_reload import ConfigHotReload

# 监听多个配置文件
config_files = {
    'main': 'config/main.yaml',
    'database': 'config/database.yaml',
    'security': 'config/security.yaml'
}

def create_reload_callback(config_name):
    \"\"\"为每个配置创建独立的回调\"\"\"
    def callback():
        print(f\"重载{config_name}配置...\")
        # 具体的重载逻辑
    return callback

# 创建多个热重载实例
hot_reloaders = {}
for name, path in config_files.items():
    hot_reloaders[name] = ConfigHotReload(
        config_path=path,
        reload_callback=create_reload_callback(name),
        auto_start=True
    )

print(\"监听3个配置文件\")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    # 停止所有监听器
    for reloader in hot_reloaders.values():
        reloader.stop()
```

---

### 示例5: 集成到训练流程

```python
from yolov8.utils.config_hot_reload import ConfigHotReload
from yolov8.core.train import train_model

class TrainingSession:
    \"\"\"训练会话，支持配置热重载\"\"\"
    
    def __init__(self, config_path='config.yaml'):
        self.config_path = config_path
        self.current_config = self.load_config()
        self.config_changed = False
        
        # 启动配置监听
        self.hot_reload = ConfigHotReload(
            config_path=config_path,
            reload_callback=self.on_config_reload,
            auto_start=True
        )
    
    def load_config(self):
        \"\"\"加载配置\"\"\"
        import yaml
        with open(self.config_path) as f:
            return yaml.safe_load(f)
    
    def on_config_reload(self):
        \"\"\"配置重载回调\"\"\"
        print(\"检测到配置变化，将在下一个epoch应用\")
        self.current_config = self.load_config()
        self.config_changed = True
    
    def train(self):
        \"\"\"训练循环\"\"\"
        for epoch in range(self.current_config['training']['epochs']):
            # 检查配置是否变化
            if self.config_changed:
                print(f\"应用新配置 (epoch {epoch})\")
                # 更新训练参数
                self.update_training_params()
                self.config_changed = False
            
            # 正常训练
            train_one_epoch(self.current_config)
    
    def update_training_params(self):
        \"\"\"更新训练参数\"\"\"
        # 更新学习率、批大小等
        pass
    
    def __del__(self):
        \"\"\"析构时停止监听\"\"\"
        if hasattr(self, 'hot_reload'):
            self.hot_reload.stop()

# 使用
session = TrainingSession('training_config.yaml')
session.train()
```

---

## 工作原理

### 文件监听流程

```
1. 用户修改配置文件
   ↓
2. watchdog检测到FileModifiedEvent
   ↓
3. ConfigFileHandler.on_modified()被调用
   ↓
4. 防抖检查 (0.5秒内重复事件被忽略)
   ↓
5. 计算文件MD5 hash
   ↓
6. 比较hash (内容未变则忽略)
   ↓
7. 调用validation_func验证新配置 (如果有)
   ↓
8. 验证通过 → 调用reload_callback
   验证失败 → 保持旧配置，输出错误
```

### 防抖机制

```python
# 示例：防止重复触发
文本编辑器保存时可能触发多个事件:
- 0.0s: FileModifiedEvent (触发重载)
- 0.1s: FileModifiedEvent (被防抖忽略)
- 0.2s: FileModifiedEvent (被防抖忽略)
- 0.6s: FileModifiedEvent (触发重载)
```

### Hash检测

```python
# 避免假阳性事件
某些编辑器在保存时不改变内容也会触发事件:
- 计算修改前的MD5: abc123...
- 计算修改后的MD5: abc123...
- Hash相同 → 忽略事件
```

---

## 最佳实践

### 1. 重载回调应该快速执行

```python
# ❌ 错误示例：阻塞操作
def slow_reload():
    重新训练模型()  # 可能需要几小时
    reload_database()  # 可能需要几分钟

# ✅ 正确示例：标记+异步处理
def fast_reload():
    global config_needs_reload
    config_needs_reload = True  # 设置标志
    # 主循环检查标志并在合适时机重载
```

### 2. 验证函数应该全面

```python
def comprehensive_validation(config_path):
    # 1. 语法检查（YAML/JSON解析）
    # 2. Schema验证（必需字段）
    # 3. 数值范围检查
    # 4. 引用完整性（路径、ID等）
    # 5. 逻辑一致性（互斥选项等）
    return all_checks_passed
```

### 3. 处理重载失败

```python
def safe_reload():
    try:
        # 保存旧配置
        old_config = current_config.copy()
        
        # 加载新配置
        current_config = load_new_config()
        
        # 尝试应用
        apply_config(current_config)
    except Exception as e:
        # 回滚到旧配置
        current_config = old_config
        logger.error(f\"配置重载失败，已回滚: {e}\")
```

### 4. 日志记录

```python
import logging

logger = logging.getLogger(__name__)

def logged_reload():
    logger.info(\"开始重载配置...\")
    try:
        # 重载逻辑
        logger.info(\"配置重载成功\")
    except Exception as e:
        logger.error(f\"配置重载失败: {e}\", exc_info=True)
```

---

## 注意事项

1. **线程安全**: watchdog在独立线程中运行，回调函数需要线程安全
2. **性能影响**: 监听大目录会影响性能，只监听特定文件
3. **文件锁**: 某些系统在文件被锁定时无法监听
4. **网络文件系统**: NFS/CIFS上的文件监听可能不可靠
5. **权限问题**: 确保应用有读取配置文件的权限

---

## 故障排除

### 问题1: 配置没有自动重载

**可能原因**:
- 文件监听器未启动
- 文件路径不正确
- 文件内容hash未变化（仅修改了时间戳）

**解决方案**:
```python
# 检查监听器状态
print(f\"监听器运行中: {hot_reload.is_running}\")

# 检查文件路径
print(f\"配置文件: {hot_reload.config_path}\")
print(f\"文件存在: {hot_reload.config_path.exists()}\")
```

### 问题2: 重载触发多次

**原因**: 编辑器可能发送多个文件修改事件

**解决方案**: 增加防抖时间
```python
hot_reload.event_handler.debounce_time = 1.0  # 增加到1秒
```

### 问题3: 验证总是失败

**调试方法**:
```python
def debug_validation(config_path):
    print(f\"验证文件: {config_path}\")
    try:
        with open(config_path) as f:
            content = f.read()
            print(f\"文件内容:\\n{content}\")
        
        # 详细验证逻辑...
        return True
    except Exception as e:
        print(f\"验证异常: {e}\")
        import traceback
        traceback.print_exc()
        return False
```

---

## 性能考虑

- **监听开销**: watchdog使用操作系统的文件监听API，开销很小
- **回调执行**: 回调函数应该轻量级，耗时操作应异步执行
- **内存占用**: 每个ConfigHotReload实例约占用10-20KB内存

---

## 依赖

```bash
pip install watchdog>=2.0.0
```

---

## 错误处理

```python
try:
    hot_reload = ConfigHotReload('config.yaml', reload_func)
except FileNotFoundError:
    print(\"配置文件不存在\")
except PermissionError:
    print(\"无权限访问配置文件\")
except Exception as e:
    print(f\"初始化失败: {e}\")
```
