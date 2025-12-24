# 1. DeepEP

## 1.1 背景知识：专家并行（Expert Parallel）

专家并行（Expert Parallelism，简称EP）是一种**模型并行策略**，将MoE模型中的不同专家分布在不同的GPU上。

### 1.1.1 EP的核心工作流程

1. **Dispatch阶段**: 将输入tokens根据路由决策分发到对应的专家GPU
2. **Compute阶段**: 各GPU上的专家独立处理分配给自己的tokens
3. **Combine阶段**: 将各专家的输出聚合回原始的token顺序

```python
# EP的基本工作流程
tokens → [路由决策] → dispatch → [专家计算] → combine → output_tokens
```

### 1.1.2 EP与传统并行策略的对比

| 并行策略 | 粒度 | 通信模式 | 适用场景 |
|---------|------|---------|---------|
| **Data Parallel (DP)** | Sample级别 | AllReduce | 通用模型，小规模 |
| **Tensor Parallel (TP)** | Tensor级别 | AllReduce | Transformer层，大模型 |
| **Pipeline Parallel (PP)** | Layer级别 | P2P通信 | 超大模型，序列模型 |
| **Expert Parallel (EP)** | Expert级别 | All-to-All | MoE模型，大规模稀疏模型 |

### 1.1.3 EP的关键特性

- **内存效率**: 只加载活跃的专家，节省显存
- **计算效率**: 不同专家可以并行计算
- **扩展性**: 可以轻松扩展到数千个专家

### 1.1.4 EP的通信需求

**EP的核心在于复杂的all-to-all通信模式**：
- 每个token可能需要发送到多个专家
- 每个专家需要接收来自多个GPU的tokens
- 需要高效的all-to-all通信来支持这种多对多映射

## 1.2 DeepEP核心概念

在深入了解DeepEP架构之前，让我们先掌握几个核心概念，这些概念是理解DeepEP设计的关键。

### 1.2.1 Buffer（通信缓冲区）

想象一下，你要去邮局寄送一批包裹给全国各地的朋友。**Buffer 就像是邮局的"分拣中心"**，它负责管理所有的包裹（数据）、选择运输方式（通信协议）、协调配送流程。

**重要关系**：Buffer 是 DeepEP 实现零拷贝通信（Zero-Copy Communication）的核心基础设施。Buffer 通过预分配内存和智能路由机制，为零拷贝通信提供了必要的硬件基础和软件架构支持。

#### 1.2.1.1 从生活场景理解Buffer

**场景1：传统快递公司**
- 你把包裹交给快递员
- 快递员把包裹运到分拣中心
- 分拣中心把包裹分类装车
- 不同地区的卡车把包裹送到目的地

**场景2：现代化物流仓库（Buffer的概念）**
- 所有货物预先存放在仓库的固定位置
- 仓库管理系统知道每个货物的位置和目的地
- 货物直接从仓库发往目的地，无需额外搬运
- 整个过程高度自动化和优化

#### 1.2.1.2 Buffer的本质：预分配的"高速缓存仓库"

**Buffer 其实就是一块预先分配好的GPU内存**，专门用来存放EP通信过程中的数据。它就像一个智能仓库：

1. **仓库空间划分**：
   - **NVLink区域**：快速存取区（就像仓库内的传送带）
   - **RDMA区域**：远程配送区（就像连接其他仓库的高速公路）

2. **智能管理**：
   - 自动判断使用哪条"运输路线"
   - 记住每个包裹的位置和去向
   - 协调多辆"卡车"的同时配送

#### 为什么需要Buffer？

**传统通信的问题**：
```python
# 每次通信都要临时分配内存
def traditional_communication():
    # 1. 申请临时内存
    temp_buffer = torch.empty_like(x)

    # 2. 拷贝数据到临时缓冲区
    temp_buffer.copy_(x)

    # 3. 进行通信
    communicate(temp_buffer)

    # 4. 释放临时内存
    del temp_buffer
```

**Buffer的方式**：
```python
# 预先分配好缓冲区，重复使用
buffer = Buffer(num_nvl_bytes=1GB, num_rdma_bytes=2GB)

# 直接使用预分配的缓冲区
recv_x = buffer.dispatch(x)  # 数据直接放进"仓库"
final_x = buffer.combine(recv_x)  # 从"仓库"直接取出
```

#### Buffer的核心特性

1. **预分配策略**：
   - 通信前就把内存准备好
   - 避免运行时的内存分配开销

2. **智能路由**：
   ```python
   # Buffer自动选择最佳通信路径
   if 单节点内通信:
       使用NVLink高速通道
   elif 多节点间通信:
       使用RDMA远程传输
   else:
       使用低延迟专用通道
   ```

3. **状态记忆**：
   - 记住通信的配置和参数
   - 缓存通信布局，避免重复计算

#### 实际工作流程

```python
# 第1步：创建Buffer仓库
buffer = Buffer(
    group=dist.group.WORLD,        # 指定哪些GPU可以"互通有无"
    num_nvl_bytes=1024**3,         # 分配1GB的"高速传送带"区域
    num_rdma_bytes=2*1024**3       # 分配2GB的"远程公路"区域
)

# 第2步：初始化仓库（建立连接）
# Buffer自动：
# - 连接所有GPU
# - 建立内存共享
# - 准备通信通道

# 第3步：使用仓库进行通信
tokens, handle, event = buffer.dispatch(
    x=tokens,                     # 把数据放进仓库
    topk_idx=expert_choices       # 告诉仓库每个包裹的去向
)

# 第4步：从仓库取回结果
final_tokens, event = buffer.combine(
    tokens,                       # 专家处理后的数据
    handle                        # 仓库记住的配送路线
)
```

**总结**：Buffer = 智能物流仓库 + 通信调度中心 + 内存管理器。它让复杂的多GPU通信变得像使用快递柜一样简单高效。

### 1.2.2 零拷贝通信（Zero-Copy Communication）

**零拷贝通信是指数据在内存中传输时避免不必要的拷贝操作**，直接在源地址和目标地址之间进行数据传输。

**重要关系**：零拷贝通信是 Buffer 设计的核心优化目标。通过 Buffer 的预分配内存策略、智能路由机制和状态记忆功能，DeepEP 实现了高效的零拷贝通信，大幅降低了通信延迟并节省了带宽。

#### 1.2.2.1 传统通信 vs 零拷贝通信

**传统通信流程**：
```
CPU内存 → 拷贝到GPU缓冲区 → GPU通信 → 拷贝回CPU内存
     ↓            ↓            ↓            ↓
  用户数据 → 通信缓冲区 → 通信缓冲区 → 结果数据
```

**零拷贝通信流程**：
```
用户数据 → 直接映射到通信缓冲区 → GPU通信 → 直接使用结果
     ↓                ↓                ↓            ↓
   源地址 →     内存映射 →        通信操作 →    目标地址
```

#### 1.2.2.2 DeepEP中的零拷贝优化

1. **内存预分配**: 通信缓冲区预先分配，避免运行时内存分配开销
2. **地址映射**: 通过IPC/NVSHMEM将远程GPU内存映射到本地地址空间
3. **直接访问**: 数据直接在通信缓冲区中处理，无需额外的拷贝操作

#### 1.2.2.3 性能优势

- **降低延迟**: 减少内存拷贝时间
- **节省带宽**: 避免重复的数据传输
- **减少内存压力**: 复用通信缓冲区

**Buffer与零拷贝通信的关系总结**：Buffer 是零拷贝通信的实现载体，而零拷贝通信是 Buffer 设计的核心价值。Buffer 通过预分配内存、智能路由和状态记忆等特性，为零拷贝通信提供了必要的基础设施支持，使得数据传输过程中避免了不必要的内存拷贝操作。

### 1.2.3 通信模式（Communication Modes）

DeepEP支持三种通信模式，针对不同的硬件拓扑和性能需求：

#### 1.2.3.1 Intranode模式（节点内通信）
- **硬件**: NVLink
- **场景**: 单节点多GPU
- **特点**: 高带宽（153-158 GB/s）
- **适用**: 训练prefilling阶段

#### 1.2.3.2 Internode模式（节点间通信）
- **硬件**: RDMA + NVLink
- **场景**: 多节点分布式训练
- **特点**: 非对称域带宽转发（43-58 GB/s）
- **适用**: 大规模分布式训练

#### 1.2.3.3 Low-Latency模式（低延迟通信）
- **硬件**: 纯RDMA
- **场景**: 推理decoding
- **特点**: 超低延迟（77-194μs）
- **适用**: 在线推理服务

### 1.2.4 Handle（通信句柄）

**Handle是通信基础设施的缓存**，只在低延迟模式下支持，用于复用固定的通信布局。

#### 1.2.4.1 Handle的工作机制

**Handle缓存的内容**：
- 数据源信息和布局范围
- 最大分发token数、专家数量等通信参数
- 打包接收计数的固定结构

**复用条件**：
- 仅限低延迟模式（`low_latency_mode=True`）
- 通信模式相对固定（相同的最大token数、专家数）
- 适用于推理场景（batch size稳定）

#### 1.2.4.2 Handle的核心价值

1. **减少CPU计算开销**: 避免重复计算通信布局（节省几毫秒）
2. **减少内存分配开销**: 复用预分配的通信缓冲区
3. **支持CUDA Graph**: 与推理优化技术配合使用

```python
# 低延迟模式下的Handle复用
buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True)

# 首次通信：建立通信基础设施
recv_x, handle, event = buffer.low_latency_dispatch(x, topk_idx, num_max_tokens, num_experts)

# 后续通信：复用基础设施布局
recv_x, _, event = buffer.low_latency_dispatch(x_new, topk_idx_new, handle=handle)
```

### 1.2.5 Event（CUDA事件）

**Event是CUDA流的"交通信号灯"**，确保异步操作的正确时序，避免数据竞争。

#### 1.2.5.1 Event的核心作用

1. **流同步**: 协调通信流和计算流的执行顺序
2. **异步通信支持**: 允许通信和计算并行执行
3. **性能监控**: 测量通信延迟和优化性能

#### 1.2.5.2 Event的工作流程

**同步机制**：
```python
# 记录计算完成的"时间戳"
event.record(compute_stream)

# 在通信流中等待计算完成
event.wait(communication_stream)

# 安全地开始通信
kernel_communicate()
```

**实际应用**：
```python
# DeepEP中的Event使用
recv_x, handle, event = buffer.dispatch(x, async_finish=True)

# 通信异步进行，可以并行做其他计算
do_other_computation()

# 等待通信完成
event.current_stream_wait()
```

### 1.2.6 通信布局（Communication Layout）

**通信布局是EP通信的"作战地图"**，决定每个token去哪里、每个GPU收发多少数据。

#### 1.2.6.1 通信布局的核心问题

**为什么需要计算通信布局？**

**核心问题**：DeepEP采用**预分配缓冲区 + 零拷贝通信**的架构设计，这要求**必须预先知道确切的通信模式**，否则无法准备接收缓冲区。

**具体挑战**：
- 每个GPU需要预先分配多大的接收缓冲区？
- 数据应该写入哪个内存位置？
- 如何确保发送方和接收方的时序同步？

在EP通信中，**数万个token需要根据路由决策分散到数百个专家上**，这是一个复杂的多对多映射关系。

**需要回答的问题**：
1. **每个GPU要发送多少数据给其他GPU？**
2. **每个专家会收到多少个token？**
3. **哪些token需要发送到哪些GPU？**
4. **数据在内存中如何排列才能高效传输？**

#### 1.2.6.2 通信布局的计算内容

通信布局通常包含以下关键信息：

**1. Token分发矩阵（Token Distribution Matrix）**
```
num_tokens_per_rank[rank_id] = 该rank需要接收的token数量
```
- 告诉每个GPU：你会收到多少个token
- 用于预分配接收缓冲区

**2. 专家负载矩阵（Expert Load Matrix）**
```
num_tokens_per_expert[expert_id] = 该专家需要处理的token数量
```
- 告诉每个专家：你会收到多少工作
- 用于预分配专家计算资源

**3. Token路由表（Token Routing Table）**
```
is_token_in_rank[token_id][rank_id] = 该token是否需要发送到该rank
```
- 0或1的二进制矩阵
- 决定每个token的去向

**4. RDMA通信矩阵（RDMA Communication Matrix）**
```
num_tokens_per_rdma_rank[rdma_rank_id] = RDMA级别rank间的token数量
```
- 跨节点通信的规划
- 优化RDMA网络流量

#### 1.2.6.3 通信布局的计算流程

```python
# 输入：token的专家选择结果
topk_idx = torch.tensor([
    [5, 12, 3],  # token 0 选择专家 5,12,3
    [8, 15, 2],  # token 1 选择专家 8,15,2
    [5, 7, 11],  # token 2 选择专家 5,7,11
])

# 计算通信布局
num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
    buffer.get_dispatch_layout(topk_idx, num_experts)
```

**计算过程**：
1. **统计每个rank的负载**：遍历所有token，统计发送到每个rank的数量
2. **统计每个专家的负载**：统计选择每个专家的token数量
3. **构建路由矩阵**：为每个token建立去向映射
4. **优化内存布局**：调整数据排列以提高传输效率

#### 1.2.6.4 通信布局的重要性

**1. 内存预分配的依据**
```python
# 根据布局信息预分配缓冲区
recv_buffer = torch.empty(num_tokens_per_rank[my_rank], hidden_size)
```

**2. 通信优化的基础**
- 确定使用NVLink还是RDMA
- 选择合适的通信算法
- 优化数据打包策略

**3. 负载均衡的保障**
- 避免某些GPU过载
- 优化专家并行效率

#### 1.2.6.5 通信布局的性能影响

**计算开销**：
- 通信布局计算通常需要几毫秒
- 但可以被Handle缓存，避免重复计算

**内存开销**：
- 路由矩阵通常很小（num_tokens × num_ranks）
- 可以复用，不需要每次重新分配

**通信效率**：
- 好的布局可以提高通信带宽利用率20-50%
- 差的布局可能导致严重的负载不均衡

**总结**：通信布局 = EP通信的"指挥部"，它将复杂的路由决策转换为具体的通信计划，确保数万个token能够高效、有序地分发到正确的专家位置。

## 1.3 项目概述

**DeepEP** 是专为 **Mixture-of-Experts (MoE)** 和 **Expert Parallelism (EP)** 设计的通信库，其**核心是高性能 all-to-all GPU 内核**，主要用于 MoE 模型的 **dispatch** 和 **combine** 操作。

### 1.3.1 核心功能定位

- **专用性**: 主要用于 MoE EP 场景下的 dispatch 和 combine 两个过程
- **底层实现**: 虽然基于 all-to-all 通信原语，但不是一个通用的 all-to-all 库
- **MoE 优化**: 所有设计和优化都围绕 MoE 的专家路由和聚合需求展开

### 1.3.2 为什么 MoE 需要 dispatch 和 combine？

在 MoE 模型中，这两个过程各自都是独立的 all-to-all 通信：

- **Dispatch**: 将 tokens 根据路由决策分发到对应的专家位置，形成多对多映射
  - 这是一个独立的 all-to-all 通信：每个 token 位置与多个专家位置通信
- **Combine**: 将专家的输出聚合回原始 token 位置，实现反向多对多映射
  - 这也是一个独立的 all-to-all 通信：每个专家位置与多个 token 位置通信

**重要说明**: dispatch 和 combine **各自都是独立的 all-to-all 通信**，而不是合起来形成一次 all-to-all。它们合起来完成 MoE 的完整通信流程，但每个阶段本身就是一个完整的 all-to-all 操作。

### 1.3.3 核心特性

- **高性能 all-to-all 内核**: 提供高吞吐量和低延迟的 GPU all-to-all 通信
- **MoE 专用优化**: 专门针对 MoE 的 dispatch 和 combine 操作进行深度优化
- **多精度支持**: 支持 FP8、BF16 等低精度操作，减少通信带宽需求
- **双模式设计**:
  - 普通内核: 用于**训练和推理prefill**阶段的**高吞吐通信**
  - 低延迟内核: 用于**推理decoding**阶段的**低延迟通信**
- **异构网络支持**: 支持 NVLink (节点内) + RDMA (节点间) 的混合通信架构

### 1.3.4 应用场景

1. **大规模 MoE 模型训练**: 如 DeepSeek-V3/R1 的专家并行训练
2. **推理服务优化**: 降低 MoE 模型的推理延迟
3. **分布式深度学习**: 专家并行通信的通用解决方案

## 1.4 核心概念

### 1.4.1 Mixture-of-Experts (MoE)

MoE 是一种稀疏的神经网络架构，通过多个"专家"子网络和门控机制来提高模型容量和效率：

- **专家 (Experts)**: 独立的子网络，每个处理特定类型的输入
- **门控网络 (Gating Network)**: 决定每个输入应该路由到哪些专家
- **Top-K 选择**: 每个 token 选择 Top-K 个最相关的专家


## 1.5 架构设计

### 整体架构

DeepEP 采用分层设计，从上到下分为：

1. **Python API 层**: 用户友好的高级接口
2. **C++ 运行时层**: 核心逻辑和内存管理
3. **CUDA 内核层**: 底层通信原语实现
4. **通信协议层**: NVLink、RDMA、NVSHMEM

#### 项目目录结构

DeepEP项目的目录结构清晰地反映了其分层架构设计：

```
DeepEP/
├── deep_ep/                 # Python API层
│   ├── __init__.py         # 包初始化，导出主要接口
│   ├── buffer.py           # 核心Buffer类，用户主要接口
│   └── utils.py            # 工具函数（事件重叠、NVLink检测等）
├── csrc/                   # C++运行时层
│   ├── CMakeLists.txt      # C++编译配置
│   ├── deep_ep.hpp         # 主头文件，定义Buffer类接口
│   ├── deep_ep.cpp         # 主实现文件，Buffer类实现
│   ├── config.hpp          # 配置相关定义
│   ├── event.hpp           # CUDA事件管理
│   └── kernels/            # CUDA内核层
│       ├── CMakeLists.txt  # CUDA编译配置
│       ├── api.cuh         # 内核API接口定义
│       ├── buffer.cuh      # 缓冲区管理
│       ├── configs.cuh     # 内核配置参数
│       ├── exception.cuh   # 异常处理
│       ├── runtime.cu      # 运行时管理
│       ├── utils.cuh       # 工具函数
│       ├── launch.cuh      # 内核启动器
│       ├── layout.cu       # 通信布局计算
│       ├── intranode.cu    # 节点内NVLink通信内核
│       ├── internode.cu    # 节点间RDMA+NVLink通信内核
│       ├── internode_ll.cu # 低延迟RDMA通信内核
│       └── ibgda_device.cuh # IBGDA设备支持
├── tests/                  # 测试套件
│   ├── test_intranode.py   # 节点内通信测试
│   ├── test_internode.py   # 节点间通信测试
│   ├── test_low_latency.py # 低延迟通信测试
│   └── utils.py            # 测试工具函数
├── figures/                # 文档插图
│   ├── low-latency.png     # 低延迟通信示意图
│   └── normal.png          # 普通通信示意图
├── third-party/            # 第三方依赖
│   ├── nvshmem.patch       # NVSHMEM补丁
│   └── README.md           # 第三方依赖说明
├── pyproject.toml          # Python项目配置
├── setup.py               # Python包安装脚本
├── install.sh             # 安装脚本
├── format.sh              # 代码格式化脚本
├── requirements-lint.txt  # 代码检查依赖
├── README.md              # 项目文档
├── LICENSE                # 开源许可证
└── .clang-format          # C++代码格式配置
```

##### 目录功能详解

**Python API层 (`deep_ep/`)**:
- `buffer.py`: 核心用户接口，实现Buffer类封装所有通信功能
- `utils.py`: 辅助功能，如`EventOverlap`类和NVLink连接检测
- `__init__.py`: 包导出，导入主要类供用户使用

**C++运行时层 (`csrc/`)**:
- `deep_ep.hpp/cpp`: 主Buffer类实现，管理内存和状态
- `config.hpp`: 编译时配置和类型定义
- `event.hpp`: CUDA事件同步管理
- `kernels/`: CUDA内核实现目录

**CUDA内核层 (`csrc/kernels/`)**:
- **通信内核**: `intranode.cu`(NVLink)、`internode.cu`(RDMA+NVLink)、`internode_ll.cu`(纯RDMA)
- **支撑组件**: `layout.cu`(通信布局)、`runtime.cu`(运行时管理)、`launch.cuh`(启动器)
- **工具组件**: `buffer.cuh`(缓冲区管理)、`configs.cuh`(参数配置)、`utils.cuh`(辅助函数)

**测试与文档**:
- `tests/`: 完整的测试套件，覆盖所有通信模式
- `figures/`: 架构示意图和性能对比图
- 各种配置文件支持项目构建和代码质量保证

**构建与部署**:
- `setup.py`、`pyproject.toml`: Python包管理
- `CMakeLists.txt`: C++/CUDA编译配置
- `install.sh`: 一键安装脚本
- 格式化和检查工具确保代码质量

这种目录结构清晰地分离了不同层次的代码，便于开发、维护和理解整个系统的架构设计。

### Python API 层

**核心类**: `deep_ep/buffer.py` 中的 `Buffer` 类

```python
class Buffer:
    # 核心属性
    num_sms: int = 20  # 使用的 SM 数量
    low_latency_mode: bool  # 是否启用低延迟模式

    # 主要方法
    def dispatch()  # 分发 token 到专家
    def combine()   # 聚合专家输出
    def get_dispatch_layout()  # 计算通信布局
```

**设计特点**:
- 统一的接口封装两种通信模式
- 自动配置管理 (SM 数量、缓冲区大小等)
- 内存生命周期管理

### C++ 运行时层

**核心文件**: `deep_ep.hpp`

**主要组件**:
- **Buffer 类**: 通信缓冲区管理
- **内存分配器**: SharedMemoryAllocator (支持 CUDA IPC 和 Fabric)
- **事件管理**: EventHandle 类用于 CUDA 事件同步

**关键数据结构**:
```cpp
struct Buffer {
    // NVLink 缓冲区
    int64_t num_nvl_bytes;
    void* buffer_ptrs[NUM_MAX_NVL_PEERS];  // 每个 peer 的缓冲区指针

    // RDMA 缓冲区
    int64_t num_rdma_bytes;
    void* rdma_buffer_ptr;

    // 通信状态管理
    int rank, rdma_rank, nvl_rank;  // 各级别的 rank 编号
    bool low_latency_mode;  // 模式标识
};
```

### CUDA 内核层

**核心实现**: `csrc/kernels/` 目录

**主要文件**:
- `intranode.cu`: 节点内 NVLink 通信
- `internode.cu`: 节点间 RDMA 通信
- `internode_ll.cu`: 低延迟 RDMA 通信

**通信原语**:
- **All-to-All**: 全对全通信，核心 MoE 通信模式
- **Barrier**: 同步原语，确保通信顺序
- **Memory Copy**: 高效的内存拷贝操作

**关键技术**:
- **SM 并行**: 使用多个 SM 并发执行通信任务
- **Warp 协作**: Warp 级别的并行 reduce 操作
- **异步执行**: 支持 CUDA 流异步执行

### 通信协议层

#### NVLink 通信
```cpp
// 节点内高速通信
- 带宽: 160 GB/s (H800)
- 延迟: 极低 (< 1us)
- 适用: 训练预填充、推理预填充
```

#### RDMA 通信
```cpp
// 节点间低延迟通信
- 协议: InfiniBand GDA (Generalized Device-side Address)
- 带宽: 50 GB/s (CX7 400Gb/s)
- 特性: IBGDA 支持、QP 管理
```

#### NVSHMEM 集成
```cpp
// 统一内存管理
- 支持: IPC 句柄交换、远程内存访问
- 特性: 自动内存同步、错误处理
- 配置: QP 深度管理、内存粒度控制
```

### 内存管理架构

#### 缓冲区设计
- **SymBuffer**: 对称缓冲区 (发送/接收分离)
- **AsymBuffer**: 非对称缓冲区 (支持不同 rank 的不同大小)
- **Buffer**: 通用缓冲区模板

#### 内存分配策略
- **NVLink 缓冲区**: 按 SM 和 rank 分配
- **RDMA 缓冲区**: 集中分配，支持大块传输
- **Workspace**: 临时工作空间，避免频繁分配

#### 生命周期管理
- **显式销毁**: 支持手动释放资源
- **异常安全**: 析构函数确保资源释放
- **IPC 支持**: 跨进程内存共享

## 1.6 通信机制详解

### 1.6.1 节点内通信 (Intra-node)

使用 NVLink 实现 GPU 间的直接内存访问：

- **优势**: 极高带宽 (160 GB/s)，低延迟
- **实现**: 基于 NVLink 的 all-to-all 通信
- **适用场景**: 单节点多 GPU 训练/推理

**通信流程**:
1. 每个 GPU 计算本 rank 需要发送给其他 rank 的 token 数量
2. 通过 barrier 同步所有 rank 的计数信息
3. 并行执行数据传输，使用前缀和优化内存布局
4. 使用 warp-level reduce 聚合数据

### 1.6.2 节点间通信 (Inter-node)

结合 NVLink 和 RDMA 的混合通信策略：

- **NVLink 域**: 节点内 GPU 间通信
- **RDMA 域**: 节点间 GPU 间通信
- **优化策略**: 非对称带宽转发 (NVLink → RDMA)

**异构通信拓扑**:
```
Node 0       Node 1
GPU0 ──┬─── GPU0
       │
GPU1 ──┼─── GPU1
       │
GPU2 ──┴─── GPU2
  │      │
 NVLink  RDMA
```

### 1.6.3 低延迟通信 (Low-latency)

专为推理解码优化的纯 RDMA 通信：

- **纯 RDMA**: 所有通信都通过 RDMA 网络
- **IBGDA 支持**: 使用 InfiniBand Generalized Device-side Address (GDA)
- **优势**: 最小化延迟，支持 CUDA Graph

**关键特性**:
- **Hook 机制**: 支持通信计算重叠
- **双缓冲**: 避免通信阻塞计算
- **QP 管理**: 每个本地专家对应一个 QP

## 1.8 使用示例分析

### 1.8.1 训练/预填充场景

```python
# 缓冲区初始化
buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes)

# 计算通信布局
num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, event = \
    buffer.get_dispatch_layout(topk_idx, num_experts)

# Dispatch: token 分发到专家
recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
    buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                   num_tokens_per_rank=num_tokens_per_rank,
                   is_token_in_rank=is_token_in_rank,
                   num_tokens_per_expert=num_tokens_per_expert)

# Combine: 专家输出聚合
combined_x, event = buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)
```

### 推理解码场景

```python
# 低延迟缓冲区初始化
buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True,
               num_qps_per_rank=num_experts//group.size())

# 低延迟 Dispatch
recv_x, recv_count, handle, event, hook = \
    buffer.low_latency_dispatch(hidden_states, topk_idx,
                               num_max_dispatch_tokens_per_rank, num_experts)

# 低延迟 Combine
combined_states, event, hook = \
    buffer.low_latency_combine(recv_x, topk_idx, topk_weights, handle)
```

## 1.9 DeepEP 使用示例详解

### 1.9.1 训练场景使用示例

#### 1.9.1.1 完整训练流程

```python
import torch
import torch.distributed as dist
from deep_ep import Buffer, Config

# 1. 初始化分布式环境
dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)

# 2. 创建通信组
group = dist.new_group(ranks=list(range(dist.get_world_size())))

# 3. 配置缓冲区大小
hidden = 7168
num_tokens = 4096
num_experts = 256
num_ranks = dist.get_world_size()

# 计算缓冲区需求
config = Buffer.get_dispatch_config(num_ranks)
num_nvl_bytes = config.get_nvl_buffer_size_hint(hidden * 2, num_ranks)
num_rdma_bytes = config.get_rdma_buffer_size_hint(hidden * 2, num_ranks)

# 4. 创建缓冲区
buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes)

# 5. 准备输入数据
x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device='cuda')
scores = torch.randn(num_tokens, num_experts, dtype=torch.float32, device='cuda')
topk_weights, topk_idx = torch.topk(scores, 8, dim=-1)  # top-8
topk_idx = topk_idx.to(torch.int64)

# 6. 计算通信布局 (可选，加速首次通信)
num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
    buffer.get_dispatch_layout(topk_idx, num_experts)

# 7. 执行 Dispatch
recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
    buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                   num_tokens_per_rank=num_tokens_per_rank,
                   num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                   is_token_in_rank=is_token_in_rank,
                   num_tokens_per_expert=num_tokens_per_expert)

# 8. 执行专家计算 (这里是简化示例)
# expert_outputs = [expert_forward(recv_x[i][:count]) for i, count in enumerate(num_recv_tokens_per_expert_list)]

# 9. 执行 Combine
combined_x, event = buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)

print(f"Rank {dist.get_rank()}: 通信完成，输出形状 {combined_x.shape}")
```

### 1.9.2 推理场景使用示例

#### 1.9.2.1 解码阶段 (Decoding) - 低延迟模式

```python
# 1. 创建低延迟缓冲区
num_max_decode_tokens = 128  # 解码 batch size
num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(
    num_max_decode_tokens, hidden, num_ranks, num_experts)

buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True,
               num_qps_per_rank=num_experts//num_ranks)

# 2. 准备解码输入
decode_tokens = 1  # 每次只处理一个新 token
x = torch.randn(decode_tokens, hidden, dtype=torch.bfloat16, device='cuda')

# 3. 执行低延迟 Dispatch
packed_recv_x, packed_recv_count, handle, event, hook = \
    buffer.low_latency_dispatch(x, topk_idx, num_max_decode_tokens, num_experts,
                               return_recv_hook=True)  # 启用 hook 用于重叠

# 4. 异步等待接收完成，同时可以执行其他计算
hook()  # 等待接收完成

# 5. 执行专家计算
# expert_outputs = low_latency_expert_forward(packed_recv_x, packed_recv_count)

# 6. 执行低延迟 Combine
combined_x, event_overlap, hook = buffer.low_latency_combine(
    packed_recv_x, topk_idx, topk_weights, handle, return_recv_hook=True)

hook()  # 等待 combine 完成
```

#### 1.9.2.2 通信计算重叠 (Communication-Compute Overlap)

```python
# 使用 hook 实现通信计算重叠
def overlapped_decode():
    # 阶段 1: 开始通信
    packed_recv_x, packed_recv_count, handle, event, hook = \
        buffer.low_latency_dispatch(x, topk_idx, num_max_decode_tokens, num_experts,
                                   return_recv_hook=True)

    # 阶段 2: 并行执行计算 (注意力等)
    attention_output = attention_forward(x)  # 与通信并行

    # 阶段 3: 等待通信完成
    hook()

    # 阶段 4: 执行专家计算
    expert_output = expert_forward(packed_recv_x, packed_recv_count)

    # 阶段 5: 开始 combine 通信
    combined_x, event_overlap, hook = buffer.low_latency_combine(
        expert_output, topk_idx, topk_weights, handle, return_recv_hook=True)

    # 阶段 6: 并行执行其他计算
    next_attention = attention_forward(next_x)  # 与 combine 并行

    # 阶段 7: 等待 combine 完成
    hook()

    return combined_x
```

## 1.10 性能优化策略

### 1.10.1 配置调优

#### 1.10.1.1 SM 数量控制

**全局设置**:
```python
Buffer.set_num_sms(24)  # 根据 GPU 架构调整
```

**推荐配置**:
- **H100/A100**: 20-24 SMs
- **V100**: 16-20 SMs
- **A6000**: 12-16 SMs

#### 1.10.1.2 自动调优配置

**获取推荐配置**:
```python
# 根据 rank 数量获取推荐配置
dispatch_config = Buffer.get_dispatch_config(num_ranks)
combine_config = Buffer.get_combine_config(num_ranks)

print(f"Dispatch config: SMs={dispatch_config.num_sms}, "
      f"threads={dispatch_config.num_threads}, "
      f"buffer={dispatch_config.buffer_size}")
```

**配置映射表** (部分):
```python
# Dispatch 配置映射
dispatch_configs = {
    2: Config(20, 24, 256, 6, 128),
    8: Config(20, 6, 256, 6, 128),
    16: Config(20, 36, 288, 20, 128),
    32: Config(20, 32, 288, 8, 128),
    64: Config(20, 32, 288, 8, 128),
}
```

#### 1.10.1.3 自定义配置

```python
from deep_ep import Config

# 自定义配置参数
custom_config = Config(
    num_sms=20,           # SM 数量
    num_threads=256,      # 线程数
    buffer_size=512,      # 缓冲区大小 (KB)
    num_frags=6,          # 分片数量
    threadblock_size=128  # 线程块大小
)

# 在 dispatch/combine 中使用
recv_x, ... = buffer.dispatch(..., config=custom_config)
combined_x, ... = buffer.combine(..., config=custom_config)
```

### 1.10.2 内存管理

**缓冲区大小计算**:
- NVLink 缓冲区: 基于隐藏层大小和专家数量
- RDMA 缓冲区: 基于最大分发 token 数和隐藏层维度

**零拷贝优化**:
- 支持直接在 RDMA 缓冲区上进行计算
- 减少 PyTorch 张量与通信缓冲区间的拷贝

### 1.10.3 网络优化

**流量隔离**:
- 使用 InfiniBand VL (Virtual Lanes) 隔离不同类型流量
- 普通内核、低延迟内核、其他工作负载分别隔离

**自适应路由**:
- 重负载环境启用自适应路由
- 轻负载环境使用静态路由

## 1.11 实际应用案例

### 1.11.1 DeepSeek-V3/R1 集成

DeepEP 是 DeepSeek 系列 MoE 模型的核心通信组件：

- **训练优化**: 支持大规模专家并行训练
- **推理加速**: 显著降低 MoE 模型的推理延迟
- **异构通信**: NVLink + RDMA 的混合架构充分利用硬件性能

### SGLang 集成详解

SGLang 是 DeepSeek 开发的推理引擎，DeepEP 是其 MoE 通信的核心组件。

#### 架构集成

**分层设计**:
```python
# sglang/srt/layers/moe/token_dispatcher/deepep.py
class DeepEPDispatcher(BaseDispatcher):
    """
    DeepEP 调度器的主要接口，集成了普通和低延迟两种模式
    """

    def __init__(self, deepep_mode: DeepEPMode = DeepEPMode.AUTO):
        # 根据模式创建对应的实现类
        if deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = _DeepEPDispatcherImplLowLatency(...)
        if deepep_mode.enable_normal():
            self._normal_dispatcher = _DeepEPDispatcherImplNormal(...)

    def dispatch(self, hidden_states, topk_output) -> DispatchOutput:
        # 分阶段执行: dispatch_a -> hook -> dispatch_b
        self.dispatch_a(hidden_states, topk_output)
        if self._deepep_dispatch_hooks:
            self._deepep_dispatch_hooks(self)  # 支持自定义 hook
        return self.dispatch_b()
```

#### 模式选择策略

**DeepEPMode 枚举**:
```python
class DeepEPMode(IntEnum):
    NORMAL = auto()      # 仅普通模式
    LOW_LATENCY = auto() # 仅低延迟模式
    AUTO = auto()        # 自动选择 (根据推理阶段)
```

**运行时模式切换**:
```python
def _get_impl(self) -> _DeepEPDispatcherImplBase:
    is_extend_in_batch = get_is_extend_in_batch()  # 检测是否为预填充
    resolved_mode = self.deepep_mode.resolve(is_extend_in_batch)

    if resolved_mode == DeepEPMode.NORMAL:
        return self._normal_dispatcher      # 预填充使用普通模式
    elif resolved_mode == DeepEPMode.LOW_LATENCY:
        return self._low_latency_dispatcher # 解码使用低延迟模式
```

#### 缓冲区管理

**全局缓冲区池**:
```python
class DeepEPBuffer:
    _buffer = None  # 全局单例缓冲区

    @classmethod
    def get_deepep_buffer(cls, group, hidden_size, param_bytes, deepep_mode, ...):
        if cls._buffer is not None:
            return cls._buffer

        # 动态计算缓冲区大小
        num_nvl_bytes, num_rdma_bytes = 0, 0

        if deepep_mode.enable_normal():
            # 普通模式缓冲区计算
            for config in (dispatch_config, combine_config):
                num_nvl_bytes = max(config.get_nvl_buffer_size_hint(...), num_nvl_bytes)
                num_rdma_bytes = max(config.get_rdma_buffer_size_hint(...), num_rdma_bytes)

        if deepep_mode.enable_low_latency():
            # 低延迟模式缓冲区计算
            num_rdma_bytes = max(Buffer.get_low_latency_rdma_size_hint(...), num_rdma_bytes)

        # 创建缓冲区
        cls._buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes, ...)
        return cls._buffer
```

#### 性能优化集成

**FP8 通信优化**:
```python
def dispatch_a(self, hidden_states, topk_output):
    use_fp8 = not envs.SGLANG_DEEPEP_BF16_DISPATCH.get()
    if use_fp8:
        # 使用 FP8 减少通信开销
        hidden_states = sglang_per_token_group_quant_fp8(
            hidden_states, 128, column_major_scales=True)
```

**通信计算重叠**:
```python
def dispatch_a(self, hidden_states, topk_output):
    # 返回 hook 用于重叠
    packed_recv_x, packed_recv_count, handle, event, hook = \
        buffer.low_latency_dispatch(..., return_recv_hook=True)

def dispatch_b(self):
    hook() if self.return_recv_hook else event.current_stream_wait()
```

#### 配置管理

**环境变量配置**:
```python
# sglang/srt/environ.py
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = get_int_env_var(
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK", 64)

SGLANG_DEEPEP_BF16_DISPATCH = get_bool_env_var(
    "SGLANG_DEEPEP_BF16_DISPATCH", False)
```

**JSON 配置支持**:
```python
class DeepEPConfig:
    def __init__(self):
        config_str = get_deepep_config()  # 从环境变量读取 JSON 配置
        if config_str:
            config_parsed = load_json_config(config_str)
            self.normal_dispatch_config = Config(**config_parsed["normal_dispatch"])
            self.normal_combine_config = Config(**config_parsed["normal_combine"])
```

### DeepSeek-V3/R1 生产实践

DeepEP 在 DeepSeek-V3/R1 中的应用：

#### 训练场景
- **大规模并行**: 支持数千 GPU 的专家并行训练
- **异构通信**: NVLink + RDMA 的混合架构充分利用硬件
- **性能优化**: FP8 通信 + 优化的内核实现

#### 推理场景
- **低延迟解码**: 纯 RDMA 通信实现极低延迟
- **动态批量**: 支持变长输入的动态 batch 处理
- **容错机制**: 支持 rank 故障检测和恢复

#### 性能成果
- **训练吞吐量**: 显著提升 MoE 模型训练效率
- **推理延迟**: 将 MoE 推理延迟降低至可接受范围
- **资源利用**: 提高 GPU 和网络资源的利用率

### 其他集成案例

#### 社区分支项目

**InfiniBand 增强**:
- `Infrawaves/DeepEP_ibrc_dual-ports_multiQP`: 多 QP 和双端口 NIC 支持

**诊断工具**:
- `antgroup/DeepXTrace`: 慢 rank 定位和性能分析工具

**实验性功能**:
- `DeepEP/hybrid-ep`: TMA 指令和 PCIe 支持
- `DeepEP/eager`: 低延迟协议优化
- `DeepEP/zero-copy`: 通信缓冲区零拷贝

## 1.12 技术亮点与挑战

### 技术亮点

1. **异构网络优化**: 巧妙结合 NVLink 和 RDMA 的优势
2. **低延迟设计**: 纯 RDMA + hook 机制实现通信计算重叠
3. **精度支持**: 原生支持 FP8，减少通信带宽需求
4. **CUDA Graph 兼容**: 支持推理服务的高性能需求

### 技术挑战

1. **复杂性管理**: 多种通信模式和配置选项
2. **调试困难**: 分布式通信的调试和性能分析复杂
3. **硬件依赖**: 对特定 GPU 架构和网络硬件的依赖

## 1.13 学习建议

### 入门路径

1. **理解基础概念**: MoE 原理、专家并行基本概念
2. **掌握核心 API**: Buffer 类的基本使用方法
3. **学习配置调优**: 不同场景下的性能优化配置
4. **实践集成**: 在实际项目中集成 DeepEP

### 进阶方向

1. **内核实现研究**: 深入理解 CUDA 内核的实现细节
2. **性能分析**: 学习通信性能分析和瓶颈识别
3. **扩展开发**: 基于 DeepEP 开发新的通信原语

## 1.14 通信机制实现细节

### 节点内通信实现

**核心函数**: `notify_dispatch` (intranode.cu)

**通信步骤**:
1. **计数交换**: 每个 GPU 计算要发送给其他 GPU 的 token 数量
2. **Barrier 同步**: 使用 `barrier_block` 确保所有 GPU 就绪
3. **前缀和计算**: 计算数据布局的偏移量
4. **并行传输**: 使用多个 SM 并发执行数据传输
5. **Warp 聚合**: 使用 warp-level reduce 优化小数据传输

**关键优化**:
```cpp
// SM 并行处理不同目标 rank
auto sm_id = static_cast<int>(blockIdx.x);
auto dst_rank = sm_id - 1;

// Warp 内并行处理 token
auto lane_id = thread_id % 32;
for (int i = token_start_idx + lane_id; i < token_end_idx; i += 32) {
    count += is_token_in_rank[i * kNumRanks + dst_rank];
}
count = warp_reduce_sum(count);  // Warp 级聚合
```

### 节点间通信实现

**核心函数**: `notify_dispatch` (internode.cu)

**异构通信架构**:
- **NVLink 域**: 节点内 GPU 间高速通信
- **RDMA 域**: 节点间 GPU 间低延迟通信

**通信流程**:
1. **本地同步**: 节点内 GPU 通过 NVLink 同步计数信息
2. **跨节点同步**: 使用 NVSHMEM 同步不同节点的计数信息
3. **混合传输**: 根据目标位置选择 NVLink 或 RDMA 传输
4. **异步操作**: 使用 `nvshmemi_ibgda_put_nbi_warp` 实现异步传输

**关键数据结构**:
```cpp
struct SourceMeta {
    int src_rdma_rank;                    // 源 RDMA rank
    int is_token_in_nvl_rank_bits;        // 位掩码标识 token 所属的 NVLink rank
};

// 混合通信拓扑
auto rdma_rank = rank / NUM_MAX_NVL_PEERS;  // RDMA 级别 rank
auto nvl_rank = rank % NUM_MAX_NVL_PEERS;   // NVLink 级别 rank
```

### 低延迟通信实现

**核心文件**: `internode_ll.cu`

**通信特点**:
- **纯 RDMA**: 所有通信通过 InfiniBand 网络
- **预分配缓冲区**: 固定大小的接收缓冲区
- **QP 映射**: QP 数量等于本地专家数量

**关键机制**:
```cpp
// QP 映射: 每个本地专家对应一个 QP
auto qp_id = expert_id % num_qps_per_rank;

// 异步传输: 非阻塞发送
nvshmemi_ibgda_put_nbi_warp(buffer, target_addr, size, dst_rank, qp_id);

// Hook 机制: 支持通信计算重叠
if (return_recv_hook) {
    // 返回 hook 函数，不等待接收完成
    return hook_function;
} else {
    // 等待接收完成
    nvshmemi_ibgda_quiet(dst_rank, qp_id);
}
```

## 1.15 两种通信模式对比

### 普通内核 (Normal Kernels)

**适用场景**:
- 模型训练阶段 (Training)
- 推理预填充阶段 (Prefilling)
- 大批量 token 处理

**性能特征**:
- **高吞吐量**: 153-158 GB/s (NVLink), 43-58 GB/s (RDMA)
- **高延迟**: 需要 CPU 同步接收计数
- **不支持 CUDA Graph**: 隐含 CPU-GPU 同步

**通信特点**:
- 动态缓冲区分配
- 精确的 token 计数同步
- 支持任意 batch size

**API 使用**:
```python
# 普通模式缓冲区
buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes, low_latency_mode=False)

# Dispatch (需要等待接收计数)
recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
    buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights)

# Combine
combined_x, event = buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)
```

### 低延迟内核 (Low-latency Kernels)

**适用场景**:
- 推理解码阶段 (Decoding)
- 小批量 token 处理 (典型 128 tokens)
- 实时推理服务

**性能特征**:
- **低延迟**: 77-194 us
- **适中带宽**: 39-127 GB/s
- **支持 CUDA Graph**: 无 CPU 同步

**通信特点**:
- 固定大小缓冲区
- 预分配接收空间
- Hook-based 重叠执行

**API 使用**:
```python
# 低延迟模式缓冲区
buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True,
               num_qps_per_rank=num_experts//group.size())

# Dispatch (返回 hook 用于重叠)
recv_x, recv_count, handle, event, hook = \
    buffer.low_latency_dispatch(hidden_states, topk_idx, num_max_dispatch_tokens_per_rank, num_experts,
                               return_recv_hook=True)

# Combine (支持重叠)
combined_states, event_overlap, hook = \
    buffer.low_latency_combine(recv_x, topk_idx, topk_weights, handle, return_recv_hook=True)
```

### 模式选择指南

| 场景 | 推荐模式 | 原因 |
|------|----------|------|
| 大规模训练 | 普通内核 | 高吞吐量，适合大批量处理 |
| 预填充推理 | 普通内核 | 平衡性能，支持变长输入 |
| 解码推理 | 低延迟内核 | 极低延迟，支持 CUDA Graph |
| 实时服务 | 低延迟内核 | 确定性延迟，可预测性能 |
| 小批量处理 | 低延迟内核 | 优化小 batch 性能 |

### 技术对比总结

| 特性 | 普通内核 | 低延迟内核 |
|------|----------|-------------|
| **延迟** | 高 (需要 CPU 同步) | 低 (纯 GPU 操作) |
| **吞吐量** | 高 | 中等 |
| **CUDA Graph** | ❌ | ✅ |
| **Batch Size** | 任意 | 小批量 (≤256) |
| **缓冲区** | 动态分配 | 预分配固定大小 |
| **通信协议** | NVLink + RDMA | 纯 RDMA |
| **计算重叠** | 有限 | Hook-based 高级重叠 |
| **QP 数量** | 基于 SM 数量 | 等于本地专家数 |

---

## 1.16 学习总结

通过系统性的学习，我们已经深入理解了 DeepEP 项目：

### 核心收获

1. **架构理解**: 掌握了 DeepEP 的分层设计，从 Python API 到 CUDA 内核的完整架构

2. **通信机制**: 深入理解了 NVLink + RDMA 的异构通信架构和两种通信模式的差异

3. **性能优化**: 学习了 SM 控制、缓冲区管理、配置调优等关键优化技术

4. **实际应用**: 通过 SGLang 集成案例，理解了 DeepEP 在生产环境中的应用模式

### 技术亮点

- **异构通信优化**: 巧妙结合 NVLink 和 RDMA 的优势
- **低延迟设计**: 纯 RDMA + hook 机制实现通信计算重叠
- **灵活模式**: 支持训练和推理的不同性能需求
- **易用性**: 简洁的 Python API 封装复杂的底层实现

### 学习建议

1. **理论基础**: 先理解 MoE 和专家并行的基本概念
2. **代码实践**: 从测试代码开始，逐步理解 API 使用
3. **性能调优**: 学习配置选择和环境变量设置
4. **生产应用**: 参考 SGLang 等项目的集成经验

### 未来发展方向

DeepEP 仍在快速发展中，值得关注的特性包括：
- **TMA 指令支持**: 进一步提升内存访问效率
- **多级缓存优化**: 更好的内存层次结构利用
- **自适应算法**: 动态选择最优通信策略
- **扩展通信原语**: 支持更多并行模式

---

## 1.17 参考资料

### 官方资源
- [DeepEP GitHub 仓库](https://github.com/deepseek-ai/DeepEP)
- [DeepEP 文档](https://deepep.readthedocs.io/)
- [DeepSeek-V3 论文](https://github.com/deepseek-ai/DeepSeek-V3)

### 相关项目
- [SGLang](https://github.com/sgl-project/sglang) - DeepEP 的主要集成项目
- [vLLM](https://github.com/vllm-project/vllm) - 另一个支持 MoE 的推理引擎
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) - MoE 训练框架

### 学习资料
- [Mixture of Experts Explained](https://huggingface.co/blog/moe) - MoE 基础概念
- [Expert Parallelism in Deep Learning](https://arxiv.org/abs/2312.04427) - 专家并行综述
- [RDMA and GPUDirect](https://developer.nvidia.com/blog/gpudirect-rdma/) - GPU 通信技术

---

*作者：赵兆峰 | 学习时间：2025年1月 | 基于 DeepEP v1.0.0*

*持续更新中...*
