# 【大模型推理小记：SGLang在昇腾NPU上的专家并行实现】

## 引言

SGLang是一款高性能transformer推理框架，支持多种AI芯片。专家并行（Expert Parallelism）是MoE模型分布式推理的关键技术，用于解决单设备内存不足的问题。本文介绍SGLang在昇腾NPU上基于DeepEP通信库实现的专家并行方案。

## 背景知识：专家并行（Expert Parallel）

在深入SGLang的EP架构实现之前，我们需要先理解EP相关的基本概念。

### MoE模块

这里先简单分享一下什么是MoE（Mixture of Experts），因为它是专家并行的基础。

Mixture of Experts（MoE）是一种条件计算架构，它允许模型在推理时只激活MoE层中的部分参数（专家，本质就是原来Transformer中的FFN）。这通过将原本稠密的FFN分解为多个"专家"子网络的“稀疏网络”，每个专家专门处理特定类型的输入。

简单打个比方：想象你是一个餐厅老板，有很多厨师（专家），每个厨师擅长做不同类型的菜。当顾客点菜时，你不会让所有厨师都参与，而是根据菜品类型选择最合适的厨师来做。这就是MoE的核心思想。

MoE的工作流程主要包括以下几个阶段：

- **路由机制**：通过一个路由器网络计算每个token与各个专家的相关性得分，决定应该由哪个专家来处理
- **Top-K选择**：根据路由得分选择最相关的K个专家（通常K=2-8）
- **专家计算**：被选中的专家并行计算各自的输出，每个专家独立处理分配给它的tokens
- **结果聚合**：将各个专家的输出按照路由权重进行加权求和，得到最终结果

MoE的设计带来了两个主要优势：
1) **计算效率**：每次推理只激活部分专家而不是所有专家参数都参与前向，大幅降低了计算开销；
2) **模型容量**：通过横向扩展专家数量来学习不同领域的专业知识，使得模型参数量可以随专家数量线性扩展，同时保持每次前向计算的计算量基本不变。

<插图>

### DeepSeek中的MoE网络架构

以DeepSeek-V2为例讲解MoE模块的网路架构，它的MoE模块包含：

**路由专家（Routed Experts）**：动态选择的专家集合，每个token会根据路由决策选择最相关的专家。

**共享专家（Shared Experts）**：始终参与计算的专家，保证模型的基本表达能力。

在DeepSeek-V2中，模型被组织为多层MoE结构，每一层都包含路由逻辑和专家集合。

### 专家并行的理论基础

专家并行（Expert Parallelism，简称EP）是专门为MoE模型设计的分布式训练和推理技术。它的核心思想是**将不同的专家分配到不同的设备上并行计算**，从而突破单设备内存限制，实现大规模MoE模型的训练。

#### 为什么需要专家并行？

传统的分布式训练方法包括：
- **数据并行（DP）**：每个设备维护完整的模型副本，处理不同batch的数据
- **张量并行（TP）**：将单个层拆分到多个设备（如将一个大的矩阵乘法拆分）
- **流水线并行（PP）**：将模型的不同层分配到不同设备

但这些方法在MoE模型面前都面临挑战：
- MoE的总参数量通常是激活参数量的数倍（例如总参数量100B，激活参数量仅12B）
- 传统并行方法无法有效处理这种稀疏激活的特性
- 专家并行专门解决"如何在多设备间智能和放置好各个专家"的问题

#### 运作流程详解

专家并行的完整运作流程可以分为以下阶段：

**阶段1：路由计算（每个设备独立执行）**
- 输入tokens: `X ∈ R^{B × H}` (B=batch size, H=hidden size)
- 路由网络计算每个token的专家得分: `scores = router(X) ∈ R^{B × E}`
- Top-K选择: `topk_indices, topk_weights = topk(scores, k)`

**阶段2：Token分发（Dispatch）**
- 每个设备将其负责的token按照topk_indices分发给目标设备
- 使用All-to-All通信：`sent_tokens = all_to_all(tokens, topk_indices)`

**阶段3：专家计算（各设备并行执行）**
- 每个设备在其本地专家上执行前向计算
- `expert_outputs = experts[local_expert_ids](sent_tokens)`

**阶段4：结果聚合（Combine）**
- 再次使用All-to-All通信收集所有专家的输出
- `final_outputs = all_to_all(expert_outputs, reverse_indices)`
- 按照路由权重加权求和：`output = Σ(topk_weights ⊗ expert_outputs)`


### SGLang中DeepSeekV2的MoE实现

在SGLang中，DeepSeek-V2的MoE实现被封装在`DeepseekV2MoE`类中。这个类是整个MoE架构的核心，包含了四个关键组件：

```python
class DeepseekV2MoE(nn.Module):
    def __init__(self, ...):
        # ...
        self.gate = MoEGate(...)           # 路由计算
        self.topk = TopK(...)              # Top-K选择
        self.experts = get_moe_impl_class(...)  # 专家集合
        self.shared_experts = DeepseekV2MLP(...) # 共享专家
```

路由流程从输入token开始，经过门控网络计算路由分数，然后通过Top-K选择确定参与计算的专家，最后由专家集合执行实际计算，并将各个专家的结果进行加权聚合得到最终输出。

## SGLang中的EP架构层次

SGLang实现了三层递进的MoE架构设计。

### 高层MoE模块：DeepseekV2MoE

`DeepseekV2MoE`是SGLang中MoE架构的顶层抽象，它整合了路由选择、专家计算和结果聚合的完整流程。这个类通过组合不同的子模块，实现了端到端的MoE推理。

### MoE模块具体实现

SGLang通过`get_moe_impl_class()`函数动态选择合适的MoE实现类，本质上就是一个工厂模式。这个函数根据当前的硬件配置和量化设置，返回最优的MoE实现。

#### FusedMoE：基础MoE实现

FusedMoE是SGLang的基础MoE实现，采用经典的三阶段处理流程。它的核心代码如下：

```python
class FusedMoE(torch.nn.Module):
    def forward(self, hidden_states: torch.Tensor, topk_output: TopKOutput):
        # 第一阶段：分发 (Dispatch)
        dispatch_output = self.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )

        # 第二阶段：专家计算 (MoE Core)
        combine_input = self.run_moe_core(dispatch_output=dispatch_output)

        # 第三阶段：聚合 (Combine)
        final_hidden_states = self.dispatcher.combine(combine_input=combine_input)

        return final_hidden_states
```

其中`run_moe_core`方法负责执行专家计算：

```python
def run_moe_core(self, dispatch_output: DispatchOutput) -> CombineInput:
    return self.quant_method.apply(
        layer=self,
        dispatch_output=dispatch_output,
    )
```

#### DeepEPMoE：集成DeepEP通信

DeepEPMoE继承自FusedMoE，但在通信层使用了DeepEP库进行优化。它的核心特点是使用专门的DeepEP分发器：

```python
class DeepEPMoE(FusedMoE):
    def forward(self, hidden_states: torch.Tensor, topk_output: TopKOutput):
        # 使用DeepEP分发器进行高效通信
        dispatch_output = self.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )

        # 继承FusedMoE的计算流程
        combine_input = self.run_moe_core(dispatch_output)
        hidden_states = self.dispatcher.combine(combine_input=combine_input)

        return hidden_states
```

DeepEPMoE的核心优势在于使用了NVLink/RDMA通信，能够高效处理专家并行中的all-to-all通信需求。

#### NpuFuseEPMoE：昇腾深度融合

NpuFuseEPMoE是专为昇腾NPU设计的深度融合实现，它将传统的三阶段流程压缩为一次硬件调用：

```python
class NpuFuseEPMoE(DeepEPMoE):
    def forward(self, hidden_states, topk_output):
        # 端到端融合：一次性完成所有操作
        return self.dispatcher.dispatch(
            hidden_states=hidden_states,
            topk_output=topk_output,
            gmm1_permuted_weight=self.w13_weight,
            gmm1_permuted_weight_scale=self.w13_weight_scale,
            gmm2_weight=self.w2_weight,
            gmm2_weight_scale=self.w2_weight_scale,
        ).hidden_state
```

### 核心组件解析

#### 分发器(Dispatcher)机制

虽然MoE实现类有不同的层次结构，但各种MoE后端实现的核心其实是**dispatcher的工厂模式**。SGLang通过动态创建不同的dispatcher来适配不同的硬件和通信需求：

- **FusedMoE**使用标准的PyTorch分发器
- **DeepEPMoE**使用DeepEP分发器进行高效的NVLink/RDMA通信
- **NpuFuseEPMoE**使用专门的NpuFuseEPDispatcher实现深度融合

这个dispatcher工厂模式的设计使得SGLang能够：
1. **硬件适配**：根据硬件特性选择最优的通信策略
2. **性能优化**：针对不同场景使用专门优化的通信协议
3. **扩展性**：轻松添加新的硬件支持而无需修改高层逻辑

分发器负责token的路由和数据传输。SGLang实现了多种分发器：

**StandardDispatcher**：标准分发实现，支持专家ID重映射和量化优化：

```python
class StandardDispatcher(BaseDispatcher):
    def dispatch(self, hidden_states, topk_output):
        # EP模式：专家ID重映射到本地设备
        if moe_ep_size > 1:
            self.local_expert_mapping = create_expert_mapping()
            topk_output = remap_expert_ids(topk_output, self.local_expert_mapping)

        # 可选FP4量化优化通信带宽
        if should_use_flashinfer_cutlass_moe_fp4_allgather():
            hidden_states, hidden_states_scale = quantize_and_allgather(...)

        return StandardDispatchOutput(hidden_states, hidden_states_scale, topk_output)
```

**NpuFuseEPDispatcher**：昇腾融合分发器，实现端到端融合：

```python
class NpuFuseEPDispatcher(BaseDispatcher):
    def dispatch(self, hidden_states, topk_output, **kwargs):
        # 深度融合：token路由 + 专家计算 + 结果聚合 + 权重应用
        hidden_states, _ = self._get_buffer().fused_deep_moe(
            hidden_states=hidden_states,
            topk_idx=topk_output.topk_ids,
            topk_weights=topk_output.topk_weights,
            gmm1_permuted_weight=kwargs["gmm1_permuted_weight"],
            gmm1_permuted_weight_scale=kwargs["gmm1_permuted_weight_scale"],
            gmm2_weight=kwargs["gmm2_weight"],
            gmm2_weight_scale=kwargs["gmm2_weight_scale"],
        )
        return FuseEPDispatchOutput(hidden_states)
```

### DeepEP通信库简介

DeepEP是SGLang用于专家并行通信的高性能库。它通过RDMA技术和通信融合等技术，大幅降低了专家并行的通信开销。

## DeepEP-Ascend架构深度剖析

DeepEP-Ascend是专为昇腾NPU优化的DeepEP版本，它充分利用了昇腾NPU的硬件特性。

### DeepEP-Ascend的核心组件

DeepEP-Ascend的核心是Buffer类和DeepEPBuffer管理器：

```python
class DeepEPBuffer:
    """DeepEP缓冲区管理器（单例模式）"""
    _buffer = None

    @classmethod
    def get_deepep_buffer(cls, group, hidden_size, param_bytes, deepep_mode, ...):
        # 创建NORMAL/LOW_LATENCY模式的缓冲区
        return Buffer(...)

class Buffer:
    """底层缓冲区实现"""
    def fused_deep_moe(self, hidden_states, topk_idx, topk_weights,
                      gmm1_permuted_weight, gmm2_weight, ...):
        # 融合操作：通信 + 计算 + 聚合
        pass
```

### 通信优化策略

DeepEP-Ascend通过通信融合技术，将传统的2次All-to-All通信优化为1次融合操作：

**传统模式**：2次all-to-all通信
```
Token分发 → 专家计算 → 结果聚合
```

**DeepEP融合模式**：1次融合操作
```
fused_deep_moe() → 最终结果
```

**核心优势**：
- 通信次数减半（2次→1次）
- RDMA硬件加速，避免CPU拷贝
- 内存效率提升，减少中间存储

### SGLang基于DeepEP-Ascend的EP实现

NpuFuseEPMoE通过DeepEP-Ascend实现了完整的端到端融合：

#### 完整数据流路径

```
Input Tokens [batch_size, hidden_size]
    ↓
MoEGate (线性变换)
    ↓
Router Logits [batch_size, num_experts]
    ↓
TopK路由选择 (Biased Grouped Top-K)
    ↓
topk_weights, topk_ids [batch_size, topk]
    ↓
NpuFuseEPMoE.forward()
    ↓
NpuFuseEPDispatcher.dispatch() - 传递所有权重参数
    ↓
DeepEPBuffer.get_deepep_buffer() - 获取通信缓冲区
    ↓
Buffer.fused_deep_moe() - 核心融合操作
    ↓
DeepEP执行：Token路由 + 专家计算 + 结果聚合 + 权重应用
    ↓
Output Tokens [batch_size, hidden_size]
```

#### 权重应用模式对比

**传统FusedMoE模式**：
```python
# 在run_moe_core中分阶段应用权重
def run_moe_core(self, dispatch_output):
    # 专家计算时应用量化权重
    output = expert_compute(dispatch_output.hidden_states)
    output = self.quant_method.apply(output, self.expert_weights)
    return output
```

**NpuFuseEPMoE融合模式**：
```python
# 权重直接传递给DeepEP，一次性完成所有操作
def forward(self, hidden_states, topk_output):
    return self.dispatcher.dispatch(
        hidden_states=hidden_states,
        topk_output=topk_output,
        # 所有权重参数直接传递
        gmm1_permuted_weight=self.w13_weight,    # 门控+上投影权重
        gmm1_permuted_weight_scale=self.w13_weight_scale,
        gmm2_weight=self.w2_weight,               # 下投影权重
        gmm2_weight_scale=self.w2_weight_scale,
    ).hidden_state
```

#### 关键优化点

1. **权重预传递**：所有权重在dispatch阶段传递，避免重复拷贝
2. **内存布局优化**：权重按NPU要求格式预处理
3. **融合计算**：在DeepEP内部完成GEMM计算，减少数据移动
4. **量化集成**：权重scale参数随权重一起传递，内部处理量化

## 总结与展望

SGLang在昇腾NPU上的专家并行实现，是软硬件协同优化的典范。通过DeepEP-Ascend的深度融合技术，SGLang将专家并行的通信开销降到了最低，实现了在大规模MoE模型上的高效推理。

这项工作不仅展现了SGLang团队在系统优化方面的深厚功力，也为AI推理框架的设计提供了宝贵的经验。

---

*本文是作者在学习SGLang和昇腾NPU过程中的一些心得体会，希望能对同行有所启发。如有不当之处，欢迎指正交流。*

