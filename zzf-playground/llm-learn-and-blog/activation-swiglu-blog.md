# SwiGLU 激活函数简介

## 什么是 SwiGLU？

SwiGLU（Swish-Gated Linear Unit）是一种结合了 **Swish 激活函数**和 **GLU（Gated Linear Unit）门控机制**的激活函数。它在 Transformer 架构中，特别是在大语言模型（如 PaLM、LLaMA）中得到了广泛应用。

## 数学公式

SwiGLU 的数学表达式为：

$$SwiGLU(\mathbf{x}) = Swish(\mathbf{x}\mathbf{W} + \mathbf{b}) \odot (\mathbf{x}\mathbf{V} + \mathbf{c})$$

其中：
- `W` 和 `V` 是两个不同的权重矩阵
- `b` 和 `c` 是相应的偏置项
- `⊙` 表示逐元素相乘（Hadamard 积）
- $Swish(x) = x \cdot \sigma(x)$ - 平滑的自门控激活函数，结合了ReLU和sigmoid的优点。注：Swish中的beta参数通常设为1，因为其效果可被权重矩阵吸收
- $\sigma(x) = sigmoid(x) = \frac{1}{1 + e^{-x}}$ - sigmoid激活函数，输出范围(0,1)

## 核心思想

SwiGLU 的核心思想是**双层门控机制**：
1. **第一个分支**：$Swish(\mathbf{x}\mathbf{W} + \mathbf{b})$ - Swish激活函数（内部已包含sigmoid门控），产生主要特征
2. **第二个分支**：$\mathbf{x}\mathbf{V} + \mathbf{c}$ - 线性变换，作为GLU层面的门控信号（未经sigmoid激活）
3. **门控操作**：两个分支逐元素相乘，第二个分支控制第一个分支的输出强度

## 特点

### 激活函数特性

从函数图像和数学分析可以看出Swish（SwiGLU的核心组件）的关键特性：

1. **平滑性**：Swish函数处处可导，没有ReLU那样的硬截止点，这使得梯度可以平滑流动
2. **非单调性**：在负值区域（x < 0），函数先下降后上升，这种"U型"特性允许模型学习更复杂的模式
3. **有界下界**：当x → -∞时，Swish(x) → 0，但不会完全为0，避免了ReLU的死神经元问题（输入为负时梯度为0，导致神经元无法更新）
4. **无界上界**：当x → +∞时，Swish(x) → x，保持线性增长，有利于大值激活
5. **自门控机制**：Swish = x · sigmoid(x)，sigmoid部分自然地起到门控作用，控制信息流

这些特性使得Swish在深层网络中表现优异，特别是在Transformer架构中，能够更好地处理复杂的语言模式。

![alt text](image.png)

### 优势
- **更好的表达能力**：门控机制允许模型学习更复杂的非线性变换
- **梯度流动**：Swish 函数相比 ReLU 有更好的梯度特性，避免死神经元问题
- **实验验证**：在多个大语言模型中表现出色，如 PaLM、LLaMA 等

### 计算成本
- 相比标准的 FFN（Feed-Forward Network），SwiGLU 需要**两倍的参数**（W 和 V 两个权重矩阵）。因为SwiGLU 使用两个独立的线性变换来生成门控信号和主要特征，而传统 FFN 通常只有一个权重矩阵
- 计算量也相应增加。因为需要进行两次矩阵乘法运算（xW 和 xV）而不是一次，增加了计算开销

## 在 Transformer 中的应用

在 Transformer 的 FFN 层中，SwiGLU 通常替代传统的 ReLU 或 GELU：

**传统 FFN（2层MLP）：**
$$FFN(\mathbf{x}) = ReLU(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$$

*注：Transformer的FFN本质上就是2层MLP，中间加激活函数。*

**使用 SwiGLU 的 FFN：**
$$FFN(\mathbf{x}) = SwiGLU(\mathbf{x})\mathbf{W}_2 + \mathbf{b}_2$$
$$= [Swish(\mathbf{x}\mathbf{W} + \mathbf{b}) \odot (\mathbf{x}\mathbf{V} + \mathbf{c})]\mathbf{W}_2 + \mathbf{b}_2$$

### 真实开源代码示例

#### 1. HuggingFace Transformers中的LLaMA实现
```python
class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # SwiGLU的核心组件：门控分支和主要特征分支
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)

        # 激活函数通常是SiLU（Swish的近似）
        self.act_fn = ACT2FN[config.hidden_act]  # 通常是SiLU

    def forward(self, x):
        # SwiGLU公式实现：SiLU(gate_proj(x)) * up_proj(x)，然后通过down_proj降维
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
```

#### 2. vLLM中的高效SwiGLU实现
```python
@CustomOp.register("silu_and_mul")
class SiluAndMul(CustomOp):
    """An activation function for SwiGLU.

    The function computes x -> silu(x[:d]) * x[d:] where d = x.shape[-1] // 2.
    """

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native实现"""
        d = x.shape[-1] // 2
        # 将输入x一分为二：前一半用于SiLU激活，后一半保持线性，最后相乘
        # 这是因为x已经是concat(gate_proj(x), up_proj(x))的结果
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """CUDA优化实现"""
        d = x.shape[-1] // 2
        output_shape = (x.shape[:-1] + (d, ))
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(out, x)  # 融合算子
        return out
```

#### 3. SGLang中的多平台SwiGLU实现
```python
class SiluAndMul(CustomOp):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """基础PyTorch实现"""
        d = x.shape[-1] // 2
        # 将输入x一分为二：前一半用于SiLU激活，后一半保持线性，最后相乘
        # 这是因为x已经是concat(gate_proj(x), up_proj(x))的结果
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """CUDA加速实现"""
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        silu_and_mul(x, out)  # 调用CUDA内核
        return out

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        """NPU专用实现"""
        out = torch_npu.npu_swiglu(x)  # 昇腾NPU优化算子
        return out
```

### 关键实现细节

1. **参数布局**：输入x被分成两半，前半部分用于SiLU激活，后半部分直接相乘
2. **内存优化**：现代实现使用融合算子，避免临时张量创建
3. **多平台支持**：不同硬件平台有专门优化的实现
4. **量化友好**：这种结构天然支持量化操作

## 与其他激活函数的对比

| 激活函数 | 公式 | 特点 |
|---------|------|------|
| ReLU | $\max(0, x)$ | 简单高效，但存在死神经元问题 |
| GELU | $x \cdot \Phi(x)$ | 平滑，在 BERT 中表现良好 |
| Swish | $x \cdot \sigma(x)$ | 平滑且自门控 |
| SwiGLU | $Swish(\mathbf{x}\mathbf{W} + \mathbf{b}) \odot (\mathbf{x}\mathbf{V} + \mathbf{c})$ | 显式门控机制，表达能力更强 |

## 总结

SwiGLU 通过结合 Swish 激活函数和门控机制，为 Transformer 模型提供了更强的表达能力。虽然增加了参数量和计算成本，但在大语言模型中，这种权衡通常是值得的。这也是为什么 LLaMA、PaLM 等现代 LLM 选择使用 SwiGLU 的原因。

