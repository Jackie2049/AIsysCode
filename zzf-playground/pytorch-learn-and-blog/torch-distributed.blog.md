# 【大模型训练笔记】分布式训练利器torch.distributed

## 前言

PyTorch Distributed（`torch.distributed`）是 PyTorch 生态系统中分布式训练的核心模块，为现代深度学习提供了强大的多进程、多节点并行计算能力。本指南将系统性地剖析 torch.distributed 的核心组件和实际应用，致力于帮助开发者建立对分布式训练的全面理解。

本文聚焦于实用 API 和工程最佳实践，通过丰富的代码示例和架构分析，让读者能够在实际项目中自信地应用分布式技术。

::: tip
本文档内容基于 PyTorch 官方文档和大规模分布式训练实践经验整理，适用于从入门到进阶的各个阶段学习者。
:::

## 目录

1. [PyTorch分布式概述](#PyTorch分布式概述)
2. [初始化和进程组管理](#初始化和进程组管理)
3. [分布式多进程](#分布式多进程)
4. [举例：基于torch.distributed实现张量并行](#举例基于torch.distributed实现张量并行)



## PyTorch分布式概述

Torch.Distributed 提供了以下核心功能：

- **分布式进程间通信**：多进程间的通信机制，比如
  - `torch.distributed.all_reduce()` - 集合通信
  - `torch.distributed.send()` / `torch.distributed.recv()` - 点对点通信
- **分布式多进程**：多进程并行的底层支持，比如
  - `torch.distributed.init_process_group(backend='nccl')` - NCCL后端（GPU优化）
  - `torch.distributed.init_process_group(backend='gloo')` - Gloo后端（CPU/GPU通用）
  - `torch.distributed.init_process_group(backend='mpi')` - MPI后端（HPC集群）
  - `torch.distributed.is_nccl_available()` - 检查后端可用性
- **分布式数据并行**：DDP、FSDP 等训练模式
  - `torch.nn.parallel.DistributedDataParallel` - DDP类
  - `torch.distributed.fsdp.FullyShardedDataParallel` - FSDP类
  - `torch.utils.data.distributed.DistributedSampler` - 分布式采样器
- **自动梯度同步**：参数和梯度的分布式同步
  - 集成在DDP/FSDP中的自动梯度同步机制

### 核心概念

#### 进程组 (Process Group)
**定义**：一组可以相互通信的进程，是分布式通信的基本单位。

**相关API**：
- `torch.distributed.group.WORLD` - 默认全局进程组
- `torch.distributed.new_group(ranks)` - 创建自定义进程组

**举例**：
```python
# 默认全局进程组，包含所有进程
global_group = torch.distributed.group.WORLD

# 自定义进程组，只包含rank 0,1,2
custom_group = torch.distributed.new_group(ranks=[0, 1, 2])
```

#### rank（进程标识符）
**定义**：进程在进程组中的唯一标识符，从0开始编号。

**相关API**：
- `torch.distributed.get_rank()` - 获取当前进程的global_rank

**分类**：
- **global_rank**：全局进程组中的rank，范围为0到world_size-1
- **local_rank**：单节点内的本地rank，通常对应GPU编号

**举例**：
```python
# 单机4卡训练场景
# 节点0: 4个进程，local_rank = 0,1,2,3
# 节点1: 4个进程，local_rank = 0,1,2,3

# global_rank 计算公式:
# global_rank = node_rank * local_world_size + local_rank

# 示例：2节点，每节点4卡
# 节点0上的GPU0: local_rank=0, global_rank=0
# 节点0上的GPU1: local_rank=1, global_rank=1
# 节点0上的GPU2: local_rank=2, global_rank=2
# 节点0上的GPU3: local_rank=3, global_rank=3
# 节点1上的GPU0: local_rank=0, global_rank=4
# 节点1上的GPU1: local_rank=1, global_rank=5
# 节点1上的GPU2: local_rank=2, global_rank=6
# 节点1上的GPU3: local_rank=3, global_rank=7

rank = torch.distributed.get_rank()  # 获取global_rank
local_rank = int(os.environ.get('LOCAL_RANK', 0))  # 本地rank
```

#### world_size（进程总数）
**定义**：进程组中的总进程数。

**相关API**：
- `torch.distributed.get_world_size()` - 获取进程总数

**举例**：
```python
# 单机4GPU训练
world_size = 4  # 总共4个进程

# 多机训练：2节点 x 4GPU = 8进程
world_size = 8  # 总共8个进程

world_size = torch.distributed.get_world_size()
```

#### 后端 (backend)（通信库）
**定义**：负责实际通信的底层通信库。

**相关API**：
- `torch.distributed.init_process_group(backend='...')` - 初始化指定后端
- `torch.distributed.is_nccl_available()` - 检查NCCL可用性
- `torch.distributed.is_gloo_available()` - 检查Gloo可用性
- `torch.distributed.is_mpi_available()` - 检查MPI可用性

**举例**：
```python
# GPU训练用NCCL
torch.distributed.init_process_group(backend='nccl')

# CPU训练用Gloo
torch.distributed.init_process_group(backend='gloo')

# 检查后端可用性
if torch.distributed.is_nccl_available():
    backend = 'nccl'
else:
    backend = 'gloo'
```

---

## 初始化和进程组管理

### 初始化分布式环境

torch.distributed 的初始化是分布式训练的第一步，主要通过 `torch.distributed.init_process_group()` 函数完成。

#### 基本初始化 API

```python
torch.distributed.init_process_group(
    backend='nccl',           # 通信后端
    init_method='env://',     # 初始化方法
    world_size=4,             # 总进程数
    rank=0,                   # 当前进程的rank
    timeout=datetime.timedelta(seconds=30)  # 超时时间
)
```

#### 初始化方法

1. **环境变量 (env://)** - 最常用
   - 通过环境变量传递配置信息
   - 自动检测 MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE

2. **文件系统 (file://)** - 开发环境
   - 使用共享文件系统进行协调
   - 所有进程写入同一个文件

3. **TCP (tcp://)** - 自定义
   - 直接指定主节点地址和端口
   - 格式：tcp://MASTER_ADDR:MASTER_PORT

**📍 为什么需要地址？**

`init_method` 中的地址是分布式训练的**协调中心**，解决了多进程发现和同步的关键问题：

**核心作用**：
- **进程发现**：告诉每个进程如何找到其他进程
- **信息交换**：让进程们交换 rank、world_size 等配置信息
- **同步启动**：确保所有进程同时开始训练

**为什么需要地址？**
```
机器A (进程0,1) ──┐
                    ├───> 集合点 (MASTER_ADDR:MASTER_PORT)
机器B (进程2,3) ──┘
```

分布式进程可能在**不同机器上运行**，需要一个**共同的 rendezvous point（集合点）**来协调。没有这个地址：
- 进程A 不知道进程B 在哪里
- 无法知道自己是 rank 0 还是 rank 1
- 无法知道总共有多少个进程
- 通信完全无法建立

这就是为什么需要一个"集合点"来协调所有分布式进程！

**那么，这个集合点什么时候会用到呢？**

**答案：主要在初始化阶段使用，通信阶段通常不依赖**

**初始化阶段 ✅ 必须使用**
```python
# 所有进程都需要通过 init_method 协调
torch.distributed.init_process_group(
    init_method='tcp://192.168.1.100:12345',  # ← 这里需要地址
    backend='nccl'
)
```

**通信阶段 ❌ 通常不依赖**
```python
# 一旦建立连接，通信是点对点的
torch.distributed.all_reduce(tensor)  # 不需要再指定地址
torch.distributed.broadcast(tensor, src=0)  # 直接进程间通信
```

**工作流程**
```
初始化阶段：
进程A ──连接──> MASTER_ADDR:MASTER_PORT ←──连接── 进程B
进程C ──连接──> MASTER_ADDR:MASTER_PORT ←──连接── 进程D

通信阶段：
进程A ───直接通信─── 进程B
进程C ───直接通信─── 进程D
      ↘              ↗
        MASTER节点(不再参与通信)
```

**特殊情况仍需依赖**
- **动态进程组管理**：添加新进程时可能仍需主节点协调
- **某些NCCL配置**：复杂网络拓扑下主节点参与通信协调
- **错误恢复场景**：进程崩溃后重新通过主节点协调恢复

**实际意义**：`init_method` 主要是分布式训练的**"媒人"，牵线搭桥后就可以"退场"了！**

#### 环境变量配置

在使用 `init_method='env://'` 时，需要设置以下环境变量：

- `MASTER_ADDR`: 主节点地址
- `MASTER_PORT`: 主节点端口
- `RANK`: 当前进程的rank (0 到 world_size-1)
- `WORLD_SIZE`: 总进程数

### 进程组管理

#### 默认进程组

初始化后会创建一个默认的全局进程组，可以通过以下函数获取信息：

```python
# 获取当前进程的rank
rank = torch.distributed.get_rank()

# 获取world size
world_size = torch.distributed.get_world_size()

# 检查是否已初始化
is_initialized = torch.distributed.is_initialized()
```

#### 自定义进程组

可以创建自定义的进程组来实现更灵活的通信模式：

```python
# 创建新的进程组
new_group = torch.distributed.new_group(ranks=[0, 1, 2])

# 获取特定进程组的大小
group_size = torch.distributed.get_world_size(new_group)
```

#### 进程组生命周期

```python
# 销毁进程组
torch.distributed.destroy_process_group()

# 销毁特定进程组
torch.distributed.destroy_process_group(new_group)
```

---

## 分布式多进程

PyTorch Distributed 支持多种通信后端，每种后端针对特定硬件架构和网络环境进行了深度优化。后端选择直接影响分布式训练的通信效率和整体性能。

### NCCL：GPU通信的黄金标准

**最佳选择用于 GPU 分布式训练**

```python
# 初始化NCCL后端
torch.distributed.init_process_group(
    backend='nccl',
    init_method='env://'
)
```

**特性：**
- **硬件优化**：专为 NVIDIA GPU 设计
- **高性能**：针对大张量和多GPU场景优化
- **网络支持**：支持 InfiniBand 和 RoCE
- **限制**：不支持CPU操作

**适用场景：**
- 多GPU训练（单机或多机）
- 大规模分布式训练
- 需要高通信性能的场景

### Gloo

**通用后端，支持 CPU 和 GPU**

```python
# 初始化Gloo后端
torch.distributed.init_process_group(
    backend='gloo',
    init_method='env://'
)
```

**特性：**
- **设备支持**：CPU 和 GPU 都支持
- **灵活性**：适用于各种硬件配置
- **网络支持**：支持 TCP 和 InfiniBand
- **性能**：GPU操作比NCCL稍慢，但CPU操作优秀

**适用场景：**
- CPU分布式训练
- GPU训练的fallback选项
- 开发和测试环境
- 混合CPU/GPU场景

### MPI (Message Passing Interface)

**企业级分布式计算标准**

```python
# 初始化MPI后端（需要PyTorch源码编译）
torch.distributed.init_process_group(
    backend='mpi',
    init_method='env://'
)
```

**特性：**
- **标准化**：基于MPI标准协议
- **可扩展性**：在大规模集群中表现优秀
- **成熟度**：经过多年验证的企业级解决方案
- **限制**：不支持Float16通信

**适用场景：**
- 大规模HPC集群
- 企业级分布式计算环境
- 需要MPI生态系统的场景

### 后端选择指南

#### 根据硬件选择后端

| 硬件配置 | 推荐后端 | 理由 |
|---------|---------|------|
| 单机多GPU | NCCL | 最佳GPU间通信性能 |
| 多机GPU | NCCL | 跨节点GPU通信优化 |
| CPU训练 | Gloo | 优秀的CPU通信性能 |
| HPC集群 | MPI/NCCL | 标准化和可扩展性 |
| 开发环境 | Gloo | 易用性和兼容性 |

#### 根据网络选择后端

```python
# 检查可用后端
print(torch.distributed.is_nccl_available())  # 检查NCCL
print(torch.distributed.is_gloo_available())  # 检查Gloo
print(torch.distributed.is_mpi_available())   # 检查MPI
```

#### 性能优化建议

1. **GPU训练优先使用NCCL**
   ```python
   # 确保张量在GPU上
   tensor = tensor.cuda()
   torch.distributed.all_reduce(tensor)  # NCCL自动处理
   ```

2. **CPU训练使用Gloo**
   ```python
   # 张量保持在CPU
   torch.distributed.all_reduce(tensor)  # Gloo处理CPU张量
   ```

3. **使用异步通信**
   ```python
   # 隐藏通信延迟
   handle = torch.distributed.all_reduce(tensor, async_op=True)
   # 执行其他计算
   compute_something()
   handle.wait()
   ```

4. **选择合适的数据类型**
   ```python
   # Float16 在NCCL中性能更好（如果硬件支持）
   tensor = tensor.half()
   ```

### 后端功能支持对比

| 功能 | NCCL | Gloo | MPI |
|------|------|------|-----|
| CPU张量 | ❌ | ✅ | ✅ |
| GPU张量 | ✅ | ✅ | ⚠️ |
| Float16 | ✅ | ✅ | ❌ |
| 异步操作 | ✅ | ✅ | ✅ |
| 集合通信 | ✅ | ✅ | ✅ |
| 点对点通信 | ✅ | ✅ | ✅ |
| InfiniBand | ✅ | ✅ | ✅ |
| RoCE | ✅ | ❌ | ⚠️ |

## 张量并行实现详解

### 张量并行的核心思想

张量并行（Tensor Parallelism）是一种细粒度的模型并行策略，通过将单个算子的权重矩阵分割到多个设备上来实现并行计算。与数据并行不同，张量并行关注的是**单个样本的内部并行处理**。

**设计理念**：
- **矩阵分割**：将大型权重矩阵按行或列维度分割
- **分布式计算**：各设备独立计算部分结果
- **结果聚合**：通过通信原语同步最终输出
- **适用场景**：超大规模模型的参数并行处理

### 基本原理

以线性层为例，原始计算：`y = x @ W`

**列并行 (Column Parallelism)**：
```
设备0: y0 = x @ W0  →  y0
设备1: y1 = x @ W1  →  y1
最终: y = concat([y0, y1])
```

**行并行 (Row Parallelism)**：
```
设备0: x0 @ W0  → 部分结果
设备1: x1 @ W1  → 部分结果
最终: y = sum(所有部分结果)
```

### 基于torch.distributed的实现

#### 列并行实现 (Column Parallelism)

列并行通过分割输出维度来实现并行化，特别适合注意力机制中的 Query-Key-Value 投影。

```python
class ColumnParallelLinear(nn.Module):
    """
    列并行线性层：分割输出维度，实现并行计算

    计算过程：y = x @ W + b
    分割策略：W 按列分割，每个进程处理部分输出特征
    """

    def __init__(self, input_size: int, output_size: int, world_size: int):
        super().__init__()
        self.world_size = world_size
        self.rank = dist.get_rank()

        # 验证维度可分割性
        assert output_size % world_size == 0, f"output_size ({output_size}) 必须能被 world_size ({world_size}) 整除"

        # 计算每个进程的局部输出维度
        self.local_output_size = output_size // world_size

        # 初始化局部权重矩阵 [local_output_size, input_size]
        self.weight = nn.Parameter(torch.randn(self.local_output_size, input_size))

        # 初始化局部偏置向量 [local_output_size]
        self.bias = nn.Parameter(torch.randn(self.local_output_size))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        前向传播：执行局部计算并聚合结果

        Args:
            input_tensor: 输入张量 [batch_size, input_size]

        Returns:
            output_tensor: 输出张量 [batch_size, output_size]
        """
        # Step 1: 局部矩阵乘法
        local_output = torch.matmul(input_tensor, self.weight.t()) + self.bias

        # Step 2: 收集所有进程的局部输出
        gathered_outputs = [torch.zeros_like(local_output) for _ in range(self.world_size)]
        dist.all_gather(gathered_outputs, local_output)

        # Step 3: 在输出维度上拼接所有局部结果
        final_output = torch.cat(gathered_outputs, dim=-1)

        return final_output
```

#### 行并行实现 (Row Parallelism)

行并行通过分割输入维度来实现并行化，常用于多头注意力中的输出投影层。

```python
class RowParallelLinear(nn.Module):
    """
    行并行线性层：分割输入维度，实现归约并行

    计算过程：y = x @ W + b
    分割策略：W 按行分割，每个进程处理部分输入特征
    """

    def __init__(self, input_size: int, output_size: int, world_size: int):
        super().__init__()
        self.world_size = world_size
        self.rank = dist.get_rank()

        # 验证维度可分割性
        assert input_size % world_size == 0, f"input_size ({input_size}) 必须能被 world_size ({world_size}) 整除"

        # 计算每个进程的局部输入维度
        self.local_input_size = input_size // world_size

        # 初始化局部权重矩阵 [output_size, local_input_size]
        self.weight = nn.Parameter(torch.randn(output_size, self.local_input_size))

        # 初始化全局偏置向量 [output_size] - 所有进程共享相同偏置
        self.bias = nn.Parameter(torch.randn(output_size))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        前向传播：分割输入、局部计算、全局归约

        Args:
            input_tensor: 输入张量 [batch_size, input_size]

        Returns:
            output_tensor: 输出张量 [batch_size, output_size]
        """
        # Step 1: 将输入张量按最后一个维度分割
        input_chunks = torch.chunk(input_tensor, self.world_size, dim=-1)
        local_input = input_chunks[self.rank]  # 选择当前进程对应的输入块

        # Step 2: 局部矩阵乘法
        local_output = torch.matmul(local_input, self.weight.t())

        # Step 3: 全局归约 - 对所有进程的局部输出求和
        dist.all_reduce(local_output, op=dist.ReduceOp.SUM)

        # Step 4: 添加偏置（所有进程都需要添加相同的偏置以保持梯度同步）
        local_output += self.bias

        return local_output
```

#### 3. 多层感知机张量并行实现

```python
class TensorParallelMLP(nn.Module):
    """张量并行多层感知机"""

    def __init__(self, hidden_size, world_size):
        super().__init__()
        self.world_size = world_size
        self.rank = dist.get_rank()

        # 第一层：列并行
        self.fc1 = ColumnParallelLinear(hidden_size, hidden_size * 4, world_size)
        # 第二层：行并行
        self.fc2 = RowParallelLinear(hidden_size * 4, hidden_size, world_size)

        self.gelu = nn.GELU()

    def forward(self, x):
        # 第一层：列并行
        hidden = self.fc1(x)
        hidden = self.gelu(hidden)

        # 第二层：行并行
        output = self.fc2(hidden)
        return output
```

### 梯度同步处理

张量并行需要特殊的梯度处理：

```python
def tensor_parallel_backward_hook(module, grad_input, grad_output):
    """处理张量并行的梯度同步"""
    # 确保梯度正确传播
    if hasattr(module, 'weight'):
        dist.all_reduce(module.weight.grad, op=dist.ReduceOp.SUM)
    if hasattr(module, 'bias') and module.bias is not None:
        dist.all_reduce(module.bias.grad, op=dist.ReduceOp.SUM)
    return grad_input

# 注册钩子
model.fc1.register_backward_hook(tensor_parallel_backward_hook)
model.fc2.register_backward_hook(tensor_parallel_backward_hook)
```

### 完整训练示例

```python
def train_tensor_parallel():
    """张量并行训练示例"""

    # 初始化分布式环境
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(dist.get_rank())

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # 创建模型
    model = TensorParallelMLP(hidden_size=1024, world_size=world_size)
    model = model.cuda()

    # 只优化局部参数
    optimizer = torch.optim.Adam(model.parameters())

    # 训练循环
    for batch in dataloader:
        input_data = batch['input'].cuda()

        # 前向传播
        output = model(input_data)
        loss = compute_loss(output, batch['target'].cuda())

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度同步已在钩子中处理
        optimizer.step()

        if rank == 0:
            print(f"Loss: {loss.item()}")

if __name__ == '__main__':
    train_tensor_parallel()
```

### 内存效率分析

**张量并行的优势**：
- **内存节省**：每个设备只存储模型的一部分
- **通信效率**：只同步必要的中间结果
- **扩展性**：支持超大规模模型

**与数据并行的对比**：

| 特性 | 数据并行 | 张量并行 |
|------|---------|----------|
| 内存使用 | O(N) | O(N/P) |
| 通信量 | 高（梯度同步） | 中等（中间结果） |
| 适用场景 | 中等模型 | 超大模型 |
| 实现复杂度 | 低 | 高 |

### 注意事项

#### 1. 维度要求
- 权重矩阵维度必须能被world_size整除
- 输入输出维度需要仔细规划

#### 2. 负载均衡
- 确保各设备计算量均衡
- 避免某些设备成为瓶颈

#### 3. 通信优化
- 选择合适的通信原语
- 考虑通信与计算的重叠

#### 4. 调试困难
- 张量并行调试相对复杂
- 需要验证梯度同步的正确性

### 高级应用：Megatron-LM风格实现

对于更复杂的Transformer模型，可以参考Megatron-LM的实现：

```python
class ParallelTransformerLayer(nn.Module):
    """并行Transformer层"""

    def __init__(self, hidden_size, num_heads, world_size):
        super().__init__()

        # 张量并行注意力
        self.attention = TensorParallelMultiHeadAttention(
            hidden_size, num_heads, world_size
        )

        # 张量并行前馈网络
        self.feed_forward = TensorParallelMLP(hidden_size, world_size)

        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        # 残差连接 + 注意力
        attn_output = self.attention(self.norm1(x))
        x = x + attn_output

        # 残差连接 + 前馈
        ff_output = self.feed_forward(self.norm2(x))
        x = x + ff_output

        return x
```

这个实现展示了如何将张量并行应用到完整的Transformer架构中，实现超大规模语言模型的训练。

---

## 工具函数和辅助API

Torch.Distributed 提供了丰富的工具函数，用于调试、监控和辅助开发分布式应用。

### 状态检查函数

```python
# 检查分布式环境状态
print(torch.distributed.is_initialized())      # 是否已初始化
print(torch.distributed.get_rank())            # 当前进程rank
print(torch.distributed.get_world_size())      # 进程总数
print(torch.distributed.get_backend())         # 当前后端
```

### 进程组管理工具

```python
# 获取进程组信息
default_group = torch.distributed.group.WORLD  # 默认全局组
group_size = torch.distributed.get_world_size(default_group)

# 检查进程是否在组中
print(torch.distributed.get_rank() in torch.distributed.get_process_group_ranks(default_group))
```

### 后端检查函数

```python
# 检查各种后端可用性
print("NCCL available:", torch.distributed.is_nccl_available())
print("Gloo available:", torch.distributed.is_gloo_available())
print("MPI available:", torch.distributed.is_mpi_available())
```

### 调试和监控工具

#### 性能监控

```python
import time

# 简单的通信性能测试
def benchmark_communication(tensor_size):
    tensor = torch.randn(tensor_size).cuda()

    torch.cuda.synchronize()
    start_time = time.time()

    torch.distributed.all_reduce(tensor)

    torch.cuda.synchronize()
    end_time = time.time()

    return end_time - start_time
```

#### 内存监控

```python
# GPU内存使用情况
def print_gpu_memory():
    if torch.cuda.is_available():
        print(f"Rank {torch.distributed.get_rank()}: "
              f"GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB / "
              f"{torch.cuda.memory_reserved()/1e9:.2f}GB")
```

### 实用工具函数

#### 分布式随机种子设置

```python
def set_random_seed(seed=42):
    """设置分布式训练的随机种子"""
    rank = torch.distributed.get_rank()
    torch.manual_seed(seed + rank)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)
```

#### 分布式验证

```python
def distributed_validation(model, val_loader, criterion):
    """分布式验证函数"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 收集所有进程的结果
            torch.distributed.all_reduce(loss, op=torch.distributed.ReduceOp.SUM)
            total_loss += loss.item()

            # 计算准确率
            _, predicted = outputs.max(1)
            correct = predicted.eq(targets).sum().item()
            total_correct += correct
            total_samples += targets.size(0)

    # 计算全局平均
    world_size = torch.distributed.get_world_size()
    total_loss /= world_size
    total_correct /= world_size
    total_samples /= world_size

    accuracy = total_correct / total_samples
    return total_loss, accuracy
```

#### 梯度裁剪（分布式）

```python
def distributed_clip_grad_norm_(parameters, max_norm):
    """分布式梯度裁剪"""
    # 计算全局梯度范数
    total_norm = torch.norm(torch.stack([
        torch.norm(p.grad.detach()) for p in parameters if p.grad is not None
    ]))

    torch.distributed.all_reduce(total_norm, op=torch.distributed.ReduceOp.MAX)

    # 裁剪梯度
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            if p.grad is not None:
                p.grad.detach().mul_(clip_coef)

    return total_norm
```

### 环境变量工具

#### 自动环境变量设置

```python
def setup_distributed_env(master_addr='localhost', master_port='12345'):
    """自动设置分布式环境变量"""
    import os

    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = master_port
    os.environ['RANK'] = os.environ.get('RANK', '0')
    os.environ['WORLD_SIZE'] = os.environ.get('WORLD_SIZE', '1')

    # 如果使用NCCL，设置更多环境变量
    if torch.cuda.is_available():
        os.environ['NCCL_IB_DISABLE'] = '0'  # 启用InfiniBand
        os.environ['NCCL_SOCKET_IFNAME'] = 'ib0'  # 指定网络接口
```

#### 环境变量检查

```python
def check_distributed_env():
    """检查分布式环境变量配置"""
    import os

    required_vars = ['MASTER_ADDR', 'MASTER_PORT', 'RANK', 'WORLD_SIZE']
    optional_vars = ['NCCL_IB_DISABLE', 'NCCL_SOCKET_IFNAME']

    print("=== Distributed Environment Check ===")
    for var in required_vars:
        value = os.environ.get(var, 'NOT SET')
        print(f"{var}: {value}")

    print("\nOptional variables:")
    for var in optional_vars:
        value = os.environ.get(var, 'NOT SET')
        print(f"{var}: {value}")
```

### 错误处理和恢复

#### 分布式异常处理

```python
def safe_distributed_operation(operation_func, *args, **kwargs):
    """安全的分布式操作，包含错误处理"""
    try:
        result = operation_func(*args, **kwargs)
        return result
    except Exception as e:
        rank = torch.distributed.get_rank()
        print(f"Rank {rank}: Distributed operation failed: {e}")

        # 可以选择终止所有进程或尝试恢复
        torch.distributed.destroy_process_group()
        raise e
```

#### 检查点保存（分布式）

```python
def save_checkpoint_distributed(model, optimizer, epoch, path):
    """分布式检查点保存"""
    rank = torch.distributed.get_rank()

    # 只在rank 0保存检查点
    if rank == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved at epoch {epoch}")

    # 同步所有进程
    torch.distributed.barrier()
```

### 性能分析工具

#### 通信时间分析

```python
import torch
import time

class DistributedProfiler:
    def __init__(self):
        self.comm_times = []

    def profile_communication(self, comm_func, *args, **kwargs):
        """分析通信操作的时间"""
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()

        result = comm_func(*args, **kwargs)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()

        comm_time = end_time - start_time
        self.comm_times.append(comm_time)

        rank = torch.distributed.get_rank()
        print(f"Rank {rank}: Communication took {comm_time:.4f}s")

        return result

    def get_average_comm_time(self):
        return sum(self.comm_times) / len(self.comm_times) if self.comm_times else 0
```

### 最佳实践工具

#### 分布式训练配置验证

```python
def validate_distributed_setup():
    """验证分布式训练配置"""
    issues = []

    # 检查CUDA可用性
    if not torch.cuda.is_available():
        issues.append("CUDA not available")

    # 检查进程组
    if not torch.distributed.is_initialized():
        issues.append("Distributed process group not initialized")

    # 检查rank和world_size
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    if rank >= world_size:
        issues.append(f"Invalid rank {rank} for world_size {world_size}")

    # 检查后端
    backend = torch.distributed.get_backend()
    if backend not in ['nccl', 'gloo', 'mpi']:
        issues.append(f"Unsupported backend: {backend}")

    if issues:
        for issue in issues:
            print(f"WARNING: {issue}")
        return False
    else:
        print("✓ Distributed setup validation passed")
        return True
```

这些工具函数大大简化了分布式训练的开发和调试工作，提高了开发效率和代码可靠性。

---

## 最佳实践和注意事项

### 环境配置最佳实践

#### 1. 环境变量配置

```bash
# 单机多GPU训练
export MASTER_ADDR=localhost
export MASTER_PORT=12345  # 使用未被占用的端口
export WORLD_SIZE=4       # GPU数量
export RANK=0             # 在torchrun中自动设置

# 多机训练
export MASTER_ADDR=192.168.1.100  # 主节点IP
export MASTER_PORT=12345
export WORLD_SIZE=8       # 总GPU数量
export RANK=0             # 节点0的rank为0-3，节点1的rank为4-7
```

#### 2. NCCL优化配置

```bash
# InfiniBand网络优化
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0

# PCIe优化
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

# 调试信息
export NCCL_DEBUG=INFO
```

### 代码结构最佳实践

#### 1. 分布式训练脚本模板

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup_distributed():
    """初始化分布式环境"""
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(dist.get_rank())

def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()

def main_worker(rank, world_size, args):
    """主工作函数"""
    setup_distributed()

    # 创建模型、优化器、数据加载器
    model = create_model()
    model = torch.nn.parallel.DistributedDataParallel(model)

    optimizer = create_optimizer(model)
    train_loader, val_loader = create_data_loaders()

    # 训练循环
    for epoch in range(args.epochs):
        train_loader.sampler.set_epoch(epoch)  # 重要：设置epoch以确保shuffle一致性
        train_epoch(model, train_loader, optimizer, epoch)

    cleanup_distributed()

def main():
    args = parse_args()
    world_size = torch.cuda.device_count()

    # 使用torchrun启动（推荐）
    mp.spawn(main_worker, args=(world_size, args), nprocs=world_size)

if __name__ == '__main__':
    main()
```

#### 2. 使用torchrun启动

```bash
# 单机多GPU
torchrun --nproc_per_node=4 train.py

# 多机训练
# 节点0
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 --master_addr=192.168.1.100 train.py

# 节点1
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 --master_addr=192.168.1.100 train.py
```

### 性能优化实践

#### 1. 数据加载优化

```python
# 使用DistributedSampler
train_sampler = torch.utils.data.distributed.DistributedSampler(
    dataset,
    num_replicas=dist.get_world_size(),
    rank=dist.get_rank(),
    shuffle=True
)

train_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batch_size,
    sampler=train_sampler,
    num_workers=4,  # 适当的worker数量
    pin_memory=True,  # GPU训练时启用
    drop_last=True    # 避免最后一个batch大小不一致
)
```

#### 2. 混合精度训练

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for inputs, targets in train_loader:
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    # 缩放损失并反向传播
    scaler.scale(loss).backward()

    # 梯度裁剪
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # 更新参数
    scaler.step(optimizer)
    scaler.update()
```

#### 3. 梯度累积

```python
accumulation_steps = 4

for i, (inputs, targets) in enumerate(train_loader):
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    # 累积梯度
    loss = loss / accumulation_steps
    scaler.scale(loss).backward()

    # 每accumulation_steps步更新一次参数
    if (i + 1) % accumulation_steps == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

### 调试和故障排除

#### 1. 常见问题诊断

```python
def diagnose_distributed_issues():
    """分布式训练问题诊断"""

    # 检查CUDA
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device count: {torch.cuda.device_count()}")

    # 检查分布式状态
    print(f"Distributed initialized: {dist.is_initialized()}")
    if dist.is_initialized():
        print(f"Rank: {dist.get_rank()}")
        print(f"World size: {dist.get_world_size()}")
        print(f"Backend: {dist.get_backend()}")

    # 检查进程组
    try:
        group = dist.group.WORLD
        print(f"Process group size: {dist.get_world_size(group)}")
    except:
        print("Process group check failed")

    # 检查网络连接
    try:
        # 发送测试消息
        test_tensor = torch.tensor([1.0])
        dist.all_reduce(test_tensor)
        print("Network connectivity: OK")
    except Exception as e:
        print(f"Network connectivity: FAILED - {e}")
```

#### 2. 内存问题排查

```python
def debug_memory_issues():
    """内存问题调试"""
    if torch.cuda.is_available():
        rank = dist.get_rank()
        print(f"Rank {rank} GPU memory:")
        print(f"  Allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB")
        print(f"  Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")
        print(f"  Max allocated: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

        # 检查是否有显存泄漏
        torch.cuda.empty_cache()
        print(f"  After empty cache: {torch.cuda.memory_allocated()/1e9:.2f}GB")
```

#### 3. 通信问题排查

```python
def debug_communication_issues():
    """通信问题调试"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # 测试点对点通信
    if rank == 0:
        test_tensor = torch.tensor([42.0])
        dist.send(test_tensor, dst=1)
        print("Rank 0: Sent test message")
    elif rank == 1:
        test_tensor = torch.tensor([0.0])
        dist.recv(test_tensor, src=0)
        print(f"Rank 1: Received {test_tensor.item()}")

    # 测试集合通信
    test_tensor = torch.tensor([float(rank)])
    dist.all_reduce(test_tensor)
    expected_sum = sum(range(world_size))
    print(f"Rank {rank}: AllReduce result {test_tensor.item():.1f} (expected {expected_sum})")
```

### 生产环境部署

#### 1. 容错和恢复

```python
def train_with_fault_tolerance(model, train_loader, optimizer, epochs):
    """带容错的训练函数"""
    start_epoch = 0

    # 尝试加载检查点
    try:
        checkpoint = torch.load('checkpoint.pt')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        print(f"Resumed from epoch {start_epoch}")
    except FileNotFoundError:
        print("No checkpoint found, starting from scratch")

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            for batch_idx, (data, target) in enumerate(train_loader):
                try:
                    # 训练步骤
                    optimizer.zero_grad()
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()

                except Exception as e:
                    print(f"Error in batch {batch_idx}: {e}")
                    continue

            # 保存检查点
            if dist.get_rank() == 0:
                torch.save({
                    'epoch': epoch + 1,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }, 'checkpoint.pt')

    except KeyboardInterrupt:
        print("Training interrupted by user")
        if dist.get_rank() == 0:
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, 'checkpoint_interrupt.pt')
```

#### 2. 日志和监控

```python
import logging

def setup_logging():
    """设置分布式日志"""
    rank = dist.get_rank()

    # 为每个rank创建单独的日志文件
    logging.basicConfig(
        filename=f'train_rank_{rank}.log',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    # 同时输出到控制台
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - Rank %(rank)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    # 添加rank信息到日志记录
    old_factory = logging.getLogRecordFactory()
    def record_factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        record.rank = rank
        return record
    logging.setLogRecordFactory(record_factory)

# 使用示例
setup_logging()
logging.info("Training started")
```

### 总结

Torch.Distributed 是PyTorch中功能强大的分布式训练工具包，提供了从基础通信到高级训练模式的完整解决方案。通过合理使用本文介绍的各种功能和最佳实践，可以有效地进行分布式深度学习训练。