# vLLM V0/V1引擎版本自动选择机制

## 概述

vLLM支持两种引擎架构：V0（传统架构）和V1（重构架构）。系统会根据模型配置、硬件平台和用户设置自动选择最适合的引擎版本。

## 版本选择逻辑

### 1. 环境变量控制

- **VLLM_USE_V1**: 控制是否使用V1引擎
  - 默认值：`True` (1)
  - 用户未设置时：自动尝试V1，检查兼容性后决策
  - 设为`0`：强制使用V0引擎
  - 设为`1`：强制使用V1引擎（如果不支持则报错）

### 2. 自动决策流程

```python
# 在EngineArgs.create_engine_config()中
try_v1 = envs.VLLM_USE_V1 or not envs.is_set("VLLM_USE_V1")
if try_v1 and self._is_v1_supported_oracle(model_config):
    use_v1 = True
```

### 3. 兼容性检查 (_is_v1_supported_oracle)

#### 不支持的特性（硬性要求）
- `--load-format sharded_state`
- `--logits-processor-pattern` 自定义设置
- `--preemption-mode` 非默认设置
- `--disable-async-output-proc` 非默认设置
- 特定的引导解码后端
- 计算能力低于8.0的GPU
- 不支持的KV缓存数据类型 (`--kv-cache-dtype`)
- 提示嵌入输入 (`--enable-prompt-embeds`)
- 不兼容的模型架构（非 `is_v1_compatible`）
- 并发部分预填充
- OTLP可观测性
- 不支持的注意力后端

#### 实验性特性（允许用户选择）
- 后台线程中的引擎
- 特定的分布式执行器后端
- 某些平台默认关闭V1的情况

#### 平台特定检查
- CUDA：需要至少Ampere架构（计算能力≥8.0）
- 各平台通过 `current_platform.supports_v1()` 检查
- 各平台通过 `current_platform.default_v1()` 判断默认启用状态

## 引擎创建流程

### LLMEngine.from_engine_args()

```python
@classmethod
def from_engine_args(cls, engine_args, ...):
    vllm_config = engine_args.create_engine_config(...)

    engine_cls = cls  # 默认使用V0引擎类
    if envs.VLLM_USE_V1:
        from vllm.v1.engine.llm_engine import LLMEngine as V1LLMEngine
        engine_cls = V1LLMEngine

    return engine_cls.from_vllm_config(...)
```

## 使用建议

### 推荐设置

1. **默认使用**：不设置环境变量，让系统自动选择
2. **强制V0**：`export VLLM_USE_V1=0`
3. **强制V1**：`export VLLM_USE_V1=1`

### 故障排除

- 如果遇到V1不支持的特性，系统会自动回退到V0
- 查看日志中的兼容性检查信息
- 某些平台可能默认禁用V1，需要显式启用

## 架构差异

### V0引擎（兼容模式）
- 单进程架构
- 同步处理
- 更广泛的硬件支持
- 功能完整但性能较保守

### V1引擎（重构架构）
- 异步架构（客户端-服务端分离）
- ZMQ通信
- 更精细的资源管理
- 更好的并发性能
- 更严格的兼容性要求

## 实现细节

- 版本选择在 `EngineArgs.create_engine_config()` 中完成
- 兼容性检查通过 `_is_v1_supported_oracle()` 方法实现
- 引擎实例化通过工厂方法 `LLMEngine.from_engine_args()` 完成
- V1引擎类动态导入，避免不必要的依赖

这个机制确保了vLLM能够：
- **渐进式升级**：新功能默认使用V1引擎
- **向后兼容**：不支持的功能自动回退到V0
- **用户控制**：允许用户强制选择特定版本
- **平台适配**：考虑不同硬件平台的差异
























