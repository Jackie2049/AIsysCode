# Megatron-LM 文件组织

## 1. megatron/ - 核心模块

### 1.1 core/ - 核心功能模块
#### 1.1.1 models/ - 模型规格 & 模型架构
- **`gpt/`** - GPT模型相关
  - `gpt_layer_specs.py` - GPT层规格定义
  - `gpt_model.py` - GPT模型实现
- **`bert/`** - BERT模型相关
- **`multimodal/`** - 多模态模型
- **`T5/`** - T5模型相关
- **`vision/`** - 视觉模型
- **`mimo/`** - 多模态输入输出模型
- **`huggingface/`** - HuggingFace模型适配
- **`backends.py`** - 后端引擎接口（PyTorch/TransformerEngine）
  - 定义不同计算后端的抽象接口
  - 支持PyTorch后端和TransformerEngine后端
  - spec调用backend来获取对应模块，backend对spec屏蔽了不同后端的差异
- **`common/`** - 共享组件
  - **`embeddings/`** - 嵌入层实现
    - `language_model_embedding.py` - 语言模型嵌入（词嵌入+普通PE+token嵌入+DropOut）
    - `rotary_pos_embedding.py` - RoPE
    - `yarn_rotary_pos_embedding.py` - YaRN
  - **`language_module/`** - 语言模块
    - `language_module.py` - 语言模型基类（LanguageModule）
  - **`vision_module/`** - 视觉模块
    - `vision_module.py` - 视觉模型基类（VisionModule）
  - **`model_chunk_schedule_plan.py`** - 模型块调度计划（核心调度引擎）
    - 实现细粒度流水线并行调度
    - 支持计算-通信重叠优化
    - 处理MoE和MTP特殊调度需求

#### 1.1.2 transformer/ - Transformer核心组件（部件规格 & 部件架构）
【**基础模块**】
- **`module.py`** - Megatron网络模块基类（MegatronModule、GraphableMegatronModule）
【**注意力机制**】
- **`attention.py`** - 注意力层架构（SelfAttention/CrossAttention类，包含QKV投影、输出投影等）
- **`dot_product_attention.py`** - 标准点积注意力计算实现
- **`multi_latent_attention.py`** - 多潜在注意力机制
- `attention.py`调用`core_attention`子模块，动态选择`DotProductAttention`或`MultiLatentAttention`
【**前馈网络**】
- **`mlp.py`** - 多层感知机实现
【**模型架构**】
- **`transformer_layer.py`** - Transformer单层实现
- **`transformer_block.py`** - Transformer块
【**配置 & 规格**】
- **`transformer_config.py`** - Transformer配置管理
- **`spec_utils.py`** - 规格构建工具（ModuleSpec）
- **`heterogeneous/`** - 异构Transformer
【**高级特性**】
- **`multi_token_prediction.py`** - MTP实现
- **`moe/`** - Mixture of Experts相关
  - `experts.py` - 专家网络
  - `moe_layer.py` - MoE层
  - `router.py` - 路由机制
  - `token_dispatcher.py` - Token分发器（AllGather/AllToAll/Flex分发器）
  - `fused_a2a.py` - 融合All2All通信（DeepEP集成）
【**并行与优化**】
- **`pipeline_parallel_layer_layout.py`** - 流水线并行布局
- **`cuda_graphs.py`** - CUDA图优化
- **`fsdp_dtensor_checkpoint.py`** - FSDP检查点管理
【**归一化**】
- **`torch_norm.py`** - PyTorch归一化实现
- **`torch_layer_norm.py`** - LayerNorm包装

#### 1.1.3 distributed/ - 分布式训练（DDP/FSDP）
- **`data_parallel_base.py`** - DP基类
- **`distributed_data_parallel.py`** - DDP实现
- **`distributed_data_parallel_config.py`** - DDP配置
- **`param_and_grad_buffer.py`** - 参数&梯度的缓冲区&分桶管理
- **`finalize_model_grads.py`** - 梯度同步处理
- **`torch_fully_sharded_data_parallel_config.py`** - PyTorch FSDP配置
- **`torch_fully_sharded_data_parallel.py`** - PyTorch FSDP包装器
- **`fsdp/`** - Megatron自己的FSDP实现
  - **`mcore_fsdp_adapter.py`** - Megatron-FSDP适配器
  - **`src/megatron_fsdp/`** - Megatron-FSDP核心实现
    - **`megatron_fsdp.py`** - 核心FSDP实现类
    - **`fully_shard.py`** - 完全分片功能
    - **`param_and_grad_buffer.py`** - 参数梯度缓冲
    - **`uneven_dtensor.py`** - 不均匀DTensor处理
    - **`distributed_data_parallel_config.py`** - 分布式配置
    - **`utils.py`** - FSDP工具函数

#### 1.1.4 tensor_parallel/ - 张量并行
- **`layers.py`** - 张量并行层实现（ColumnParallelLinear、RowParallelLinear等）
- **`mappings.py`** - 集合通信（scatter、gather、reduce等）
- **`cross_entropy.py`** - 张量并行交叉熵损失
- **`data.py`** - 张量并行数据处理（broadcast）

#### 1.1.5 pipeline_parallel/ - 流水线并行
- **`schedules.py`** - PP调度算法（1F1B、GPipe）
- **`p2p_communication.py`** - 点对点通信实现
- **`combined_1f1b.py`** - 1F1B
- **`bridge_communicator.py`** - 桥接通信器

#### 1.1.6 inference/ - 推理引擎

#### 1.1.7 datasets/ - 数据集

#### 1.1.8 dist_checkpointing/ - 分布式检查点
- **`core.py`** - 分布式检查点核心逻辑
- **`mapping.py`** - 参数映射和重分片
- **`optimizer.py`** - 分布式优化器状态管理
- **`serialization.py`** - 检查点序列化
- **`state_dict_utils.py`** - 状态字典工具
- **`tensor_aware_state_dict.py`** - 张量感知状态字典
- **`validation.py`** - 检查点验证
- **`strategies/`** - 检查点策略
  - `fully_parallel.py` - 完全并行检查点
  - `filesystem_async.py` - 异步文件系统检查点
  - `tensorstore.py` - TensorStore后端
  - `zarr.py` - Zarr格式支持

#### 1.1.9 optimizer/ - 优化器相关
- 各种优化器实现和配置

#### 1.1.10 fusions/ - 算子融合优化
- **`fused_cross_entropy.py`** - 融合交叉熵
- **`fused_layer_norm.py`** - 融合层归一化
- **`fused_softmax.py`** - 融合Softmax

#### 1.1.11 tokenizers/ - 分词器
- 各种分词器实现

#### 1.1.12 quantization/ - 量化支持
- 模型量化相关功能

#### 1.1.13 export/ - 模型导出

### 1.2 legacy/ - 遗留代码

### 1.3 post_training/ - 后训练

### 1.4 rl/ - 强化学习

### 1.5 training/ - 训练脚本工具
- **`arguments.py`** - 参数解析
- **`training.py`** - 核心训练循环和流程控制
- **`initialize.py`** - Megatron初始化和分布式设置
- **`global_vars.py`** - 全局变量管理和访问接口
- **`checkpointing.py`** - 检查点保存和加载
- **`yaml_arguments.py`** - YAML配置文件解析
- **`async_utils.py`** - 异步训练工具
- **`log_handler.py`** - 日志处理器
- **`ft_integration.py`** - 微调
- **`datasets/`** - 训练特定数据集
  - `sft_dataset.py` - 监督微调数据集
- **`tokenizer/`** - 训练分词器接口
  - `tokenizer.py` - 分词器构建器
  - `bert_tokenization.py` - BERT分词器
  - `gpt2_tokenization.py` - GPT-2分词器
  - `multimodal_tokenizer.py` - 多模态分词器
  - `sft_tokenizer.py` - SFT分词器

## 2. examples/ - 示例和配置

## 3. tools/ - 工具集

### 3.1 数据预处理工具
- **`preprocess_data.py`** - 通用数据预处理
- **`preprocess_mmdata.py`** - 多模态数据预处理
- **`merge_datasets.py`** - 数据集合并

### 3.2 检查点管理工具
- **`checkpoint/`** - 检查点转换器
  - `convert.py` - 检查点格式转换
  - `loader_llama_mistral.py` - LLaMA/Mistral加载器

## 4. tests/ - 测试框架

### 4.1 functional_tests/ - 功能测试
- 端到端训练和推理测试用例

### 4.2 unit_tests/ - 单元测试
- 各模块的单元测试
- 分布式、transformer、推理等组件测试

### 4.3 test_utils/ - 测试工具
- 测试辅助脚本和配置

## 5. docker/ - 容器化配置
- Dockerfile和容器化相关配置

## 6. docs/ - 文档
- API文档和用户指南