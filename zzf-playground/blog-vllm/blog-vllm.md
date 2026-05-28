# 大模型推理笔记：vLLM架构深度解析——自顶向下的宏观视角

> 本文基于 vLLM V1 架构（含 vLLM-Ascend 适配）进行系统性梳理，带你从宏观到微观，全面理解这个高性能大模型推理引擎的软件架构设计。

---

## 一、引言：vLLM 是什么？

**vLLM** 是一个专为大规模语言模型（LLM）推理优化的高性能开源引擎，由 UC Berkeley 的 SkyLab 团队开发并开源。它的核心使命是解决大模型推理中的**吞吐量瓶颈**和**显存利用率问题**。

自 2023 年发布以来，vLLM 凭借其创新的 **PagedAttention** 技术，实现了比传统推理框架（如 Hugging Face Transformers、FasterTransformer）**2-4 倍的吞吐量提升**，迅速成为工业界和学术界的主流选择。

vLLM 的核心特性包括：

- **PagedAttention**：突破性的 KV Cache 管理技术，大幅减少显存浪费
- **Continuous Batching**：动态批处理，提升 GPU 利用率
- **多模态支持**：文本、图像、视频的统一推理框架
- **多硬件后端**：CUDA、TPU、NPU（昇腾）等多种硬件平台支持
- **生产级部署**：OpenAI-compatible API、多实例负载均衡、分布式推理

---

## 二、为什么要理解 vLLM 的整体架构？

在阅读开源代码或参与实际开发时，我们常常会陷入"只见树木，不见森林"的困境——盯着某个具体的函数或类，却难以理解它在整个系统中的位置和作用。而**理解整体架构**对于以下场景至关重要：

### 1. 代码阅读与问题定位

vLLM 的代码库超过 20 万行，涉及 Python、C++、CUDA 等多种语言。如果没有清晰的架构认知，当你遇到一个 bug 时，很难快速判断：

- 问题出在请求处理层还是调度层？
- 是否需要深入到 Worker 的模型执行逻辑？
- 还是 KV Cache 管理出了问题？

清晰的架构分层能帮你**建立代码地图**，快速定位问题边界。

### 2. 性能调优与瓶颈分析

当你需要优化特定场景（如长上下文、高并发、低延迟）时，架构理解能帮助你：

- 识别瓶颈层级：是调度策略导致 GPU 空闲？还是模型执行效率不高？
- 选择合适的优化切入点：调整调度参数？更换 Attention Backend？还是优化模型并行策略？
- 评估改动的影响范围：修改调度器会影响哪些上下游模块？

### 3. 功能扩展与二次开发

如果你想为 vLLM 添加新功能（如支持新的模型架构、接入自定义硬件后端、实现新的采样策略），架构知识能帮你：

- 明确功能应该放在哪一层实现
- 理解与其他模块的交互协议
- 遵循既有设计模式，保持代码一致性

### 4. 系统选型与架构借鉴

对于正在设计自研推理系统的团队，vLLM 的分层架构设计提供了**工业级的参考范式**：

- 如何设计进程隔离与通信机制？
- 如何抽象硬件后端以支持异构计算？
- 如何实现高效的资源调度与缓存管理？

---

## 三、vLLM 整体架构概览

完整的 vLLM V1 架构类图如下（使用 PlantUML 语法描述，可复制到 [PlantUML Online Server](https://www.plantuml.com/plantuml/) 生成可视化图片）：

```plantuml
@startuml vLLM和vLLM-Ascend V1架构图

title vLLM和vLLM-Ascend V1整体架构
legend right
|= 部署模式 |= 客户端类型 |= 说明 |
| 单进程 | InprocClient | 开发调试，EngineCore在同一进程 |
| 单EngineCore | AsyncMPClient | 单推理实例，多进程隔离 |
| 多EngineCore-外部LB | DPAsyncMPClient | K8s部署，每个客户端连特定实例 |
| 多EngineCore-内部LB | DPLBAsyncMPClient | 本机多进程，客户端内部负载均衡 |
endlegend

class LLM {
    对外接口层 (V0/V1共用)
    +llm_engine: LLMEngine 推理引擎
    +request_counter: Counter 请求ID计数器
    +default_sampling_params: SamplingParams 默认采样参数
    --
    +__init__(model, tokenizer, dtype, quantization, ...)
    +generate(prompts, sampling_params, ...) -> List[RequestOutput] 文本生成接口
    +chat(messages, sampling_params, ...) -> ChatCompletionResponse
    +encode(texts, ...) -> List[EmbeddingRequestOutput]
    +embed(texts, ...) -> List[EmbeddingRequestOutput]
    +score(texts, ...) -> List[ScoringRequestOutput]
    +get_tokenizer() -> AnyTokenizer
    +set_tokenizer(tokenizer)
    +get_default_sampling_params() -> SamplingParams
    --
    -_create_engine_args() -> EngineArgs
    -_validate_and_convert_sampling_params(...)
    -_validate_and_add_requests(prompts, params, ...) 校验请求并添加到引擎（llm_engine.add_request）
    -_run_engine(...) 执行推理主循环
}

class TokenizerGroup {
    分词器管理组
    +tokenizer_id: str
    +tokenizer: AnyTokenizer
    +lora_tokenizers: LRUCache[int, AnyTokenizer]
    +enable_lora: bool
    +max_input_length: Optional[int]
    --
    +get_lora_tokenizer(lora_request) -> AnyTokenizer
    +encode(prompt, ...) -> list[int]
    +decode(tokens, ...) -> str
    +get_max_input_len(lora_request) -> Optional[int]
    --
    -_raise_if_input_too_long(encoded_tokens, lora_request)
    -_get_lora_tokenizer(lora_request)
}

class EngineCoreRequest {
    引擎核心请求 (V1数据传输对象)
    +request_id: str
    +prompt_token_ids: list[int]
    +mm_inputs: Optional[Sequence[Optional[MultiModalKwargs]]]
    +mm_hashes: Optional[list[str]]
    +mm_placeholders: Optional[list[PlaceholderRange]]
    +sampling_params: Optional[SamplingParams]
    +pooling_params: Optional[PoolingParams]
    +eos_token_id: Optional[int]
    +arrival_time: float
    +lora_request: Optional[LoRARequest]
    +cache_salt: Optional[str]
    +data_parallel_rank: Optional[int]
    +client_index: int
    +current_wave: int
    +priority: int
}

class EngineCoreOutput {
    引擎核心输出 (V1数据传输对象)
    +request_id: str
    +new_token_ids: list[int]
    +new_logprobs: Optional[LogprobsLists]
    +new_prompt_logprobs_tensors: Optional[LogprobsTensors]
    +pooling_output: Optional[torch.Tensor]
    +finish_reason: Optional[FinishReason]
    +stop_reason: Union[int, str, None]
    +events: Optional[list[EngineCoreEvent]]
    +kv_transfer_params: Optional[dict[str, Any]]
    +num_cached_tokens: int
    --
    +finished: bool  // 属性
}

class OutputProcessorOutput {
    输出处理器输出 (V1数据传输对象)
    +request_outputs: list[Union[RequestOutput, PoolingRequestOutput]]
    +reqs_to_abort: list[str]
}

class InputPreprocessor {
    输入预处理器
    +model_config: ModelConfig
    +tokenizer: Optional[TokenizerGroup]
    +mm_registry: MultiModalRegistry
    --
    +preprocess(prompt, tokenization_kwargs, ...) -> ProcessorInputs
    +get_tokenizer_group() -> TokenizerGroup
    +get_bos_token_id(lora_request) -> Optional[int]
    +get_eos_token_id(lora_request) -> Optional[int]
    +get_decoder_start_token_id() -> Optional[int]
    --
    -_process_decoder_only_prompt(...)
    -_process_encoder_decoder_prompt(...)
}

class EngineArgs {
    引擎层（LLMEngine/AsyncLLM）参数配置
    +model: str
    +tokenizer: Optional[str]
    +dtype: ModelDType
    +quantization: Optional[QuantizationMethods]
    +tensor_parallel_size: int
    +gpu_memory_utilization: float
    +max_model_len: Optional[int]
    +block_size: Optional[BlockSize]
    +scheduler_config: SchedulerConfig
    +cache_config: CacheConfig
    +parallel_config: ParallelConfig
    +load_config: LoadConfig
    +compilation_config: CompilationConfig
    --
    +create_engine_configs() -> VllmConfig
    +from_cli_args(args) -> EngineArgs
    --
    -_validate_args()
    -_set_default_args()
}

class AsyncLLM {
    异步引擎客户端 (V1)
    前台进程，负责接收请求=>输入预处理=>发给EngineCore处理=>结果后处理
    +vllm_config: VllmConfig
    +engine_core_client: EngineCoreClient
    +processor: Processor Inputs=>EngineCoreRequests
    +output_processor: OutputProcessor EngineCoreOutput=>RequestOutputs
    +stat_logger_manager: StatLoggerManager
    --
    +add_request(request_id, prompt, params, ...) -> RequestOutputCollector 请求添加到EngineCore
    +generate(request_id, prompt, sampling_params, ...) -> AsyncGenerator[RequestOutput]
    +abort_request(request_id)
    +shutdown()
    --
    -_ensure_engine_core_is_running()
    -_send_engine_core_request(request)
    -_process_engine_outputs(outputs)
}

abstract class EngineCoreClient {
    用于跟EngineCore进行通信的客户端代理
    --
    {abstract} +send_request(request: EngineCoreRequest)
    {abstract} +get_output(engine_rank: int) -> EngineCoreOutputs
    {abstract} +shutdown()
    --
    +make_client(multiprocess_mode, asyncio_mode, ...) -> EngineCoreClient 工厂方法
}

class InprocClient {
    同进程客户端 (V0兼容，AsyncLLM/EngineCore在同一进程)
    EngineCore在同一进程中，直接方法调用
    +engine_core: EngineCore
    --
    +send_request(request: EngineCoreRequest)
    +get_output() -> EngineCoreOutputs
    --
    - 直接调用engine_core.add_request()
    - 直接调用engine_core.step()
}

class MPClient {
    多进程客户端基类 (V1，AsyncLLM/EngineCore是两个进程)
    基于ZMQ的进程间通信，序列化/反序列化数据
    +zmq_context: zmq.Context
    +encoder: MsgpackEncoder
    +decoder: MsgpackDecoder
    --
    +make_async_mp_client(...) 工厂方法选择客户端类型
    +__init__(...) 调用launch_core_engines拉起EngineCore进程
    +_connect_to_engine()
    +_serialize_request(request: EngineCoreRequest)
    +_deserialize_output() -> EngineCoreOutputs
}

class SyncMPClient {
    同步多进程 (LLM类使用)
    基于同步队列的阻塞式通信
    +outputs_queue: queue.Queue
    --
    +send_request(request: EngineCoreRequest)
    +get_output() -> EngineCoreOutputs
    --
    - 阻塞等待EngineCore响应
}

class AsyncMPClient {
    异步多进程 (AsyncLLM类使用)
    基于asyncio队列的非阻塞通信
    +outputs_queue: asyncio.Queue
    --
    +send_request(request: EngineCoreRequest) -> Future
    +get_output() -> EngineCoreOutputs
    --
    - 支持并发请求处理
}

class DPAsyncMPClient {
    数据并行异步客户端 (多EngineCore实例)
    支持外部负载均衡，默认用于Kubernetes部署
    +current_wave: int 请求波次号
    +lb_engines: list[list[int]] 引擎负载统计
    --
    +__init__(...) 初始化多个EngineCore连接
    +_ensure_stats_update_task() 启动统计更新任务
    --
    - 与DPCoordinator通信获取负载信息
}

class DPLBAsyncMPClient {
    数据并行内部负载均衡客户端
    客户端内部实现负载均衡，无需外部LB
    +reqs_in_flight: dict[str, EngineIdentity] 飞行中请求跟踪
    --
    +get_core_engine_for_request(request) -> EngineIdentity 选择目标引擎
    +_handle_request_completion(request_id) 处理请求完成
    --
    - 在多个EngineCore间自动分发请求
}

class DPCoordinator {
    数据并行协调器进程 (DP>1时启动，独立进程)
    协调多个EngineCore实例，处理负载均衡和状态同步
    +proc: multiprocessing.Process 协调器进程
    +stats_publish_address: str 统计发布地址
    --
    +get_stats_publish_address() -> str 获取统计地址
    +get_engine_socket_addresses() -> tuple[str, str] 获取引擎通信地址
    --
    - 收集各EngineCore的负载统计
    - 广播请求波次同步信号
    - 协调引擎的运行/暂停状态
}

class EngineCore {
    引擎核心服务端进程 (V1)
    接收EngineCoreRequest，执行推理，产生EngineCoreOutput
    +vllm_config: VllmConfig
    +model_executor: Executor
    +scheduler: Scheduler
    +kv_cache_manager: KVCacheManager
    +structured_output_manager: StructuredOutputManager
    --
    +add_request(request: EngineCoreRequest)
    +step() -> tuple[dict[int, EngineCoreOutputs], bool]
    +shutdown()
    --
    -_initialize_kv_caches(vllm_config)
    -_schedule() -> SchedulerOutput
    -_execute_scheduler_output(scheduler_output)
    -_process_model_outputs(model_outputs)
}

class Processor {
    请求处理器(V1)
    负责参数校验，调用InputPreprocessor.preprocess进行tokenizing
    +vllm_config: VllmConfig
    +input_preprocessor: InputPreprocessor
    +tokenizer: TokenizerGroup
    --
    +process_inputs(request_id, prompt, params, ...) -> EngineCoreRequest
    --
    -_validate_logprobs(params)
    -_validate_sampling_params(params, lora_request)
    -_validate_logit_bias(params)
    -_validate_structured_output(params)
    -_validate_lora(lora_request)
    -_validate_model_inputs(inputs, lora_request)
}

class OutputProcessor {
    输出处理器 (V1)
    主要就是负责tokenizing
    +request_output_collectors: Dict[str, RequestOutputCollector]
    --
    +process_outputs(engine_outputs) -> List[RequestOutput]
    +register_request(request_id, collector)
    +finish_request(request_id)
    --
    -_collect_request_outputs(request, new_token_ids, ...)
    -_finalize_request_outputs(request_id)
}

class LLMEngine {
    引擎兼容层 (V0)
    +vllm_config: VllmConfig
    +model_config: ModelConfig
    +scheduler: Scheduler
    +model_executor: ExecutorBase
    +tokenizer: TokenizerGroup
    +input_preprocessor: InputPreprocessor
    +output_processor: OutputProcessor
    +seq_counter: Counter
    --
    +from_engine_args(engine_args, ...) -> LLMEngine 工厂方法创建推理引擎（默认使用V1引擎AsyncLLM）
    +add_request(request_id, prompt, params, ...)
    +step() -> List[RequestOutput]
    +abort_request(request_id)
    --
    -_initialize_kv_caches()
    -_process_model_outputs(ctx)
}

abstract class Executor {
    执行器抽象 (V1)
    +vllm_config: VllmConfig
    +model_config: ModelConfig
    +parallel_config: ParallelConfig
    +uses_ray: bool
    --
    +collective_rpc(method, timeout, args, kwargs) -> List[Any]
    +determine_available_memory() -> List[int]
    +get_kv_cache_specs() -> List[Dict[str, KVCacheSpec]]
    +initialize_from_config(kv_cache_configs)
    +register_failure_callback(callback)
    {abstract} +execute_model(execute_model_req) -> ModelRunnerOutput
    {abstract} +initialize_cache(kv_cache_configs)
    {abstract} +get_model() -> nn.Module
}

class MultiprocExecutor {
    多进程执行器 (V1)
    +workers: List[ProcessWorkerWrapper]
    +zmq_context: zmq.Context
    +failure_callback: FailureCallback
    --
    +collective_rpc(method, ...) -> List[Any]
    +determine_available_memory() -> List[int]
    +execute_model(execute_model_req) -> ModelRunnerOutput
    +initialize_cache(kv_cache_configs)
    +shutdown()
    --
    -_start_workers()
    -_monitor_workers()
    -_handle_worker_failure()
}

class RayDistributedExecutor {
    Ray分布式执行器 (V1)
    +workers: List[RayWorkerWrapper]
    +ray_cluster: RayCluster
    --
    +collective_rpc(method, ...) -> List[Any]
    +determine_available_memory() -> List[int]
    +execute_model(execute_model_req) -> ModelRunnerOutput
    +initialize_cache(kv_cache_configs)
    --
    -_init_ray_cluster()
    -_start_ray_workers()
}

abstract class ExecutorBase {
    执行器基类 (V0)
    +vllm_config: VllmConfig
    +model_config: ModelConfig
    +parallel_config: ParallelConfig
    +uses_ray: bool
    --
    +collective_rpc(method, timeout, args, kwargs) -> List[Any]
    +determine_num_available_blocks() -> Tuple[int, int]
    +execute_model(execute_model_req) -> List[SamplerOutput]
    +initialize_cache(num_gpu_blocks, num_cpu_blocks)
    +get_model() -> nn.Module
    {abstract} +_init_executor()
}

Executor <|-- MultiprocExecutor
Executor <|-- RayDistributedExecutor

abstract class WorkerBase {
    工作器基类 (V1)
    +vllm_config: VllmConfig
    +model_runner: GPUModelRunner|XPUModelRunner|TPUModelRunner
    +kv_cache_manager: KVCacheManager
    +device: torch.device
    --
    +execute_model(execute_model_req) -> ModelRunnerOutput
    +get_model() -> nn.Module
    +initialize_from_config(kv_cache_configs)
    +determine_available_memory() -> int
    +get_kv_cache_spec() -> Dict[str, KVCacheSpec]
    {abstract} +init_device()
    {abstract} +load_model()
    {abstract} +compile_or_warm_up_model()
}

class GPUWorker {
    GPU工作器 (V1)
    +gpu_model_runner: GPUModelRunner
    +gpu_memory_monitor: GPUMemoryMonitor
    --
    +init_device()
    +load_model()
    +compile_or_warm_up_model()
    +execute_model(...) -> ModelRunnerOutput
    +determine_available_memory() -> int
    --
    -_init_cuda_context()
    -_warm_up_gpu()
}

class CPUWorker {
    CPU工作器 (V1)
    +cpu_model_runner: CPUModelRunner
    --
    +init_device()
    +load_model()
    +compile_or_warm_up_model()
    +execute_model(...) -> ModelRunnerOutput
    --
    -_init_cpu_affinity()
    -_optimize_cpu_threads()
}

class XPUWorker {
    XPU工作器 (V1)
    +xpu_model_runner: XPUModelRunner
    --
    +init_device()
    +load_model()
    +compile_or_warm_up_model()
    --
    -_init_xpu_context()
}

class TPUWorker {
    TPU工作器 (V1)
    +tpu_model_runner: TPUModelRunner
    +tpu_mesh: TPU_Mesh
    --
    +init_device()
    +load_model()
    +compile_or_warm_up_model()
    --
    -_init_tpu_mesh()
    -_configure_tpu_topology()
}

class NPUWorker {
    NPU工作器 (vLLM-Ascend)
    +npu_model_runner: NPUModelRunner
    +cann_context: CANNContext
    --
    +init_device()
    +load_model()
    +compile_or_warm_up_model()
    +execute_model(...) -> ModelRunnerOutput
    --
    -_init_npu_context()
    -_init_cann_ops()
    -_warm_up_npu()
}

WorkerBase <|-- GPUWorker
WorkerBase <|-- CPUWorker
WorkerBase <|-- XPUWorker
WorkerBase <|-- TPUWorker
WorkerBase <|-- NPUWorker

abstract class ModelLoader {
    +load_config: LoadConfig
    --
    {abstract} +download_model(model_config)
    {abstract} +load_weights(model, model_config)
    +load_model(vllm_config, model_config) -> nn.Module
}

class DefaultLoader {
    --
    +download_model(model_config)
    +load_weights(model, model_config)
}

class BitsAndBytesLoader {
    --
    +download_model(model_config)
    +load_weights(model, model_config)
}

class GGUFLoader {
    --
    +download_model(model_config)
    +load_weights(model, model_config)
}

ModelLoader <|-- DefaultLoader
ModelLoader <|-- BitsAndBytesLoader
ModelLoader <|-- GGUFLoader

interface SchedulerInterface {
    +schedule() -> SchedulerOutput
    +update_from_output(scheduler_output, model_output)
    +get_num_unfinished_requests() -> int
    +has_unfinished_requests() -> bool
    {abstract} +reset_prefix_cache()
    {abstract} +get_prefix_cache_hit_rate() -> float
}

class Scheduler {
    调度器实现 (V1)
    +vllm_config: VllmConfig
    +kv_cache_manager: KVCacheManager
    +encoder_cache_manager: EncoderCacheManager
    +request_queue: RequestQueue
    +structured_output_manager: StructuredOutputManager
    --
    +schedule() -> SchedulerOutput
    +update_from_output(scheduler_output, model_output)
    +add_request(request)
    +abort_request(request_id)
    +get_num_unfinished_requests() -> int
    +has_unfinished_requests() -> bool
    --
    -_schedule_running()
    -_schedule_waiting()
    -_schedule_swapped()
}

class KVCacheManager {
    KV缓存管理器 (V1)
    +kv_cache_config: KVCacheConfig
    +block_pool: BlockPool
    +kv_connector: KVConnectorBase_V1
    --
    +allocate_slots(request, num_tokens) -> AllocStatus
    +free_slots(request)
    +get_kv_cache_profile() -> Dict
    +get_kv_cache_size() -> int
    --
    -_allocate_blocks(num_blocks)
    -_free_blocks(blocks)
}

class EncoderCacheManager {
    编码器缓存管理器 (V1)
    +encoder_budget: int
    +encoder_cache: Dict
    --
    +allocate_slots(request, num_tokens) -> AllocStatus
    +free_slots(request)
    +get_encoder_cache_profile() -> Dict
    --
    -_evict_if_needed()
    -_compute_budget(requests)
}

class AsyncScheduler {
    异步调度器 (V1)
    +scheduler: Scheduler
    +event_loop: asyncio.AbstractEventLoop
    --
    +schedule_async() -> Coroutine[SchedulerOutput]
    +update_from_output_async(scheduler_output, model_output)
    --
    -_run_scheduler_in_thread()
    -_handle_scheduler_result()
}

SchedulerInterface <|.. Scheduler
Scheduler *-- KVCacheManager : 管理KV缓存
Scheduler *-- EncoderCacheManager : 管理编码器缓存
AsyncScheduler *-- Scheduler : 包装

interface AllocStatus {
    +OK
    +LATER
    +NEVER
}

abstract class AttentionBackend {
    +accept_output_buffer: bool
    --
    {static} +get_name() -> str
    {static} +get_impl_cls() -> Type[AttentionImpl]
    {static} +get_builder_cls() -> Type[AttentionMetadataBuilder]
    {static} +get_kv_cache_shape(...) -> Tuple[int, ...]
}

class FlashAttentionBackend {
    --
    {static} +get_name() -> str
    {static} +get_impl_cls() -> Type[FlashAttentionImpl]
    {static} +get_builder_cls() -> Type[FlashAttentionMetadataBuilder]
}

class XFormersBackend {
    --
    {static} +get_name() -> str
    {static} +get_impl_cls() -> Type[XFormersAttentionImpl]
    {static} +get_builder_cls() -> Type[XFormersAttentionBuilder]
}

class AscendAttentionBackend {
    +accept_output_buffer: bool = True
    --
    {static} +get_name() -> str
    {static} +get_impl_cls() -> Type[AscendAttentionBackendImpl]
    {static} +get_builder_cls() -> Type[AscendAttentionMetadataBuilder]
}

AttentionBackend <|-- FlashAttentionBackend
AttentionBackend <|-- XFormersBackend
AttentionBackend <|-- AscendAttentionBackend

abstract class Platform {
    +device_name: str
    +device_type: str
    +supported_quantization: List[str]
    --
    +is_sleep_mode_available() -> bool
    +get_device_communicator_cls() -> Type[DeviceCommunicator]
    +get_device() -> torch.device
    +inference_mode()
    +synchronize()
    +mem_get_info() -> Tuple[int, int]
    +tensors_allocated() -> bool
}

class CUDA {
    +device_name: str = "cuda"
    +device_type: str = "cuda"
    +supported_quantization: List[str]
    --
    +is_sleep_mode_available() -> bool
    +get_device_communicator_cls() -> Type[DeviceCommunicator]
    +get_device() -> torch.device
    +inference_mode()
    +synchronize()
    +mem_get_info() -> Tuple[int, int]
    +tensors_allocated() -> bool
}

class NPUPlatform {
    +device_name: str = "npu"
    +device_type: str = "npu"
    +simple_compile_backend: str = "eager"
    +ray_device_key: str = "NPU"
    +device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
    +dispatch_key: str = "PrivateUse1"
    +supported_quantization: List[str]
    --
    +is_sleep_mode_available() -> bool
    +get_pass_manager_cls() -> str
    +get_device_communicator_cls() -> Type[DeviceCommunicator]
    +get_device() -> torch.device
    +inference_mode()
    +synchronize()
    +mem_get_info() -> Tuple[int, int]
    +tensors_allocated() -> bool
    +device_specific_env_setup()
    +get_model_loader_cls_map() -> Dict[str, Type[ModelLoader]]
}

Platform <|-- CUDA
Platform <|-- NPUPlatform

class DeviceCommunicator {
    --
    +all_reduce(tensor, op, group) -> torch.Tensor
    +all_gather(tensor, group) -> List[torch.Tensor]
    +reduce_scatter(tensor, op, group) -> torch.Tensor
    +barrier(group)
}

class NcclCommunicator {
    +nccl_comm: ncclComm_t
    --
    +all_reduce(tensor, op, group) -> torch.Tensor
    +all_gather(tensor, group) -> List[torch.Tensor]
    +reduce_scatter(tensor, op, group) -> torch.Tensor
    +barrier(group)
}

class PyHcclCommunicator {
    +hccl_comm: hcclComm_t
    --
    +all_reduce(tensor, op, group) -> torch.Tensor
    +all_gather(tensor, group) -> List[torch.Tensor]
    +reduce_scatter(tensor, op, group) -> torch.Tensor
    +barrier(group)
}

DeviceCommunicator <|-- NcclCommunicator
DeviceCommunicator <|-- PyHcclCommunicator

LLM *-- LLMEngine : V0引擎
LLM *-- AsyncLLM : V1引擎（默认）
LLM ..> EngineArgs : 创建配置参数
EngineArgs ..> AsyncLLM : 配置V1引擎
EngineArgs ..> LLMEngine : 配置V0引擎
LLMEngine *-- TokenizerGroup : 使用分词器管理
LLMEngine *-- InputPreprocessor : 输入预处理
InputPreprocessor *-- TokenizerGroup : 持有分词器组
'AsyncLLM *-- TokenizerGroup : 使用分词器管理
AsyncLLM *-- Processor : 输入处理
AsyncLLM *-- OutputProcessor : 输出处理
AsyncLLM *-- EngineCoreClient : 引擎通信
TokenizerGroup *-- AnyTokenizer : 管理基础分词器

EngineCoreClient <|-- InprocClient : V0兼容
EngineCoreClient <|-- MPClient : 多进程通信
MPClient <|-- SyncMPClient : 同步通信
MPClient <|-- AsyncMPClient : 异步通信
AsyncMPClient <|-- DPAsyncMPClient : 数据并行-外部LB
AsyncMPClient <|-- DPLBAsyncMPClient : 数据并行-内部LB
MPClient ..> launch_core_engines : 调用启动EngineCore进程
launch_core_engines ..> DPCoordinator : DP>1时启动协调器进程
Processor *-- InputPreprocessor : 输入预处理
Processor ..> EngineCoreRequest : 生成请求对象
EngineCoreClient ..> EngineCoreRequest : 发送请求对象
EngineCore ..> EngineCoreRequest : 接收请求对象
EngineCore ..> EngineCoreOutput : 生成输出对象
EngineCoreClient ..> EngineCoreOutput : 接收输出对象
OutputProcessor ..> EngineCoreOutput : 消费输出对象
OutputProcessor ..> OutputProcessorOutput : 生成处理器输出
AsyncLLM ..> OutputProcessorOutput : 消费处理器输出
OutputProcessor *-- IncrementalDetokenizer : 增量解码
OutputProcessor *-- LogprobsProcessor : Log概率处理
EngineCore *-- Executor : 使用执行器
Executor *-- WorkerBase : 管理工作器
WorkerBase ..> ModelLoader : 加载模型
EngineCore *-- Scheduler : 使用调度器
Scheduler *-- KVCacheManager : 管理KV缓存
Scheduler *-- EncoderCacheManager : 管理编码器缓存
Scheduler *-- AsyncScheduler : 异步调度
EngineCore *-- AttentionBackend : 执行注意力计算
NPUPlatform ..> AscendAttentionBackend : NPU特定注意力后端
NPUPlatform ..> PyHcclCommunicator : NPU设备通信器
NPUPlatform ..> NPUWorker : NPU工作器

' 多DP场景通信关系
DPCoordinator --> EngineCore : 广播波次同步信号
EngineCore --> DPCoordinator : 上报负载统计信息
DPAsyncMPClient --> DPCoordinator : 订阅负载统计
DPLBAsyncMPClient --> DPCoordinator : 订阅负载统计
DPAsyncMPClient -.-> EngineCore : 多实例连接 (外部LB)
DPLBAsyncMPClient --> EngineCore : 多实例连接 (内部LB)

class VllmConfig {
    +model_config: ModelConfig
    +cache_config: CacheConfig
    +parallel_config: ParallelConfig
    +scheduler_config: SchedulerConfig
    +device_config: DeviceConfig
    +speculative_config: SpeculativeConfig
    +load_config: LoadConfig
    +lora_config: LoRAConfig
    +decoding_config: DecodingConfig
    +observability_config: ObservabilityConfig
}

EngineArgs --> VllmConfig : 创建配置
LLMEngine --> VllmConfig : 配置
ExecutorBase --> VllmConfig : 配置
WorkerBase --> VllmConfig : 配置
Scheduler --> VllmConfig : 配置

note right of LLM : 主要用户API接口，包装底层引擎提供简化的推理接口
note right of TokenizerGroup : 分词器管理组，支持LoRA分词器缓存和多模型分词器管理
note right of EngineArgs : 引擎配置参数类，统一管理所有引擎配置选项
note right of LLMEngine : V0引擎兼容层，通过from_engine_args工厂方法创建，支持V0/V1自动选择\n• 环境变量VLLM_USE_V1控制版本选择 (默认=1启用V1)\n• _is_v1_supported_oracle()方法检查兼容性\n• 基于模型架构、硬件平台、配置参数自动决策
note right of AsyncLLM : V1异步引擎客户端，使用ZMQ与EngineCore通信
note right of EngineCore : V1引擎核心服务端，负责调度和执行
note right of Processor : V1请求处理器和验证器，负责参数验证、输入预处理、格式转换等核心功能
note right of EngineCoreRequest : V1架构中Processor→EngineCoreClient→EngineCore的数据传输对象，封装完整的推理请求信息
note right of EngineCoreOutput : V1架构中EngineCore→EngineCoreClient→OutputProcessor的数据传输对象，包含推理结果和新生成的token
note right of OutputProcessorOutput : V1架构中OutputProcessor的输出对象，包含格式化的RequestOutput和需要终止的请求列表
note right of EngineCoreClient : V1通信桥梁，负责AsyncLLM与EngineCore之间的ZMQ进程间通信，管理请求发送和响应接收
note right of OutputProcessor : V1输出处理器，将EngineCoreOutputs转换为用户友好的RequestOutput格式
note right of InputPreprocessor : 输入预处理器，支持文本编码、多模态处理、token ID管理和格式转换
note right of IncrementalDetokenizer : 增量解码器，支持流式文本生成
note right of LogprobsProcessor : Log概率处理器，计算token概率分布
note right of SchedulerInterface : V1调度器接口，定义调度行为规范
note right of Scheduler : V1调度器实现，支持连续批处理和缓存管理
note right of KVCacheManager : V1 KV缓存管理器，更精细的内存管理
note right of Executor : V1执行器抽象，支持多种分布式后端
note right of WorkerBase : V1工作器基类，更细化的硬件支持
note right of AttentionBackend : 注意力机制后端，支持多种优化实现
note right of NPUPlatform : 昇腾NPU平台适配，华为定制优化
note right of DPCoordinator : 数据并行协调器，仅在DP>1时启动rank 0进程\n• 收集各EngineCore的负载统计(等待/运行队列长度)\n• 广播请求波次同步信号，协调引擎运行/暂停状态\n• 支持外部LB和内部LB两种负载均衡模式
note right of DPAsyncMPClient : 数据并行异步客户端，支持多EngineCore实例\n• 默认用于外部负载均衡(Kubernetes one-pod-per-rank)\n• 每个客户端连接到特定的DP rank\n• 通过DPCoordinator获取全局负载信息
note right of DPLBAsyncMPClient : 数据并行内部负载均衡客户端\n• 客户端内部实现负载均衡，无需外部LB\n• 在多个EngineCore间自动分发请求\n• 维护请求路由表，支持请求追踪和完成处理

@enduml
```

---

基于上述架构图，vLLM 的软件架构可以划分为 **8 个核心层次**，自顶向下依次为：

```
┌─────────────────────────────────────────────────────────────┐
│  Serving 层（推理前端层）                                     │
│  • LLM / AsyncLLM：对外编程接口                                │
├─────────────────────────────────────────────────────────────┤
│  Engine 层（引擎层）                                          │
│  • Host前台: Processor / OutputProcessor / EngineCoreClient   │
│  • Host后台: EngineCore / EngineCoreProc / DPEngineCoreProc    │
│  • V0兼容: LLMEngine / AsyncLLMEngine                           │
├─────────────────────────────────────────────────────────────┤
│  Scheduler 层（调度层）                                       │
│  • Scheduler：请求调度器                                        │
│  • KVCacheManager：KV缓存管理                                  │
├─────────────────────────────────────────────────────────────┤
│  Executor 层（执行层）                                        │
│  • Executor / MultiprocExecutor / RayDistributedExecutor      │
├─────────────────────────────────────────────────────────────┤
│  Worker 层（工作进程层）                                       │
│  • WorkerWrapperBase / WorkerBase / Worker / NPUWorker         │
├─────────────────────────────────────────────────────────────┤
│  Runner 层（运行时层）                                        │
│  • ModelRunnerBase / GPUModelRunner / NPUModelRunner          │
│  • CUDAGraphRunner：CUDA图捕获                                 │
├─────────────────────────────────────────────────────────────┤
│  Model 层（模型仓）                                           │
│  • ModelRegistry / initialize_model / Qwen2ForCausalLM        │
│  • Qwen2Model / AutoWeightsLoader                              │
├─────────────────────────────────────────────────────────────┤
│  注意力后端层                                                 │
│  • AttentionBackend / FlashAttentionBackend                  │
│  • AttentionImpl / FlashAttentionImpl                          │
└─────────────────────────────────────────────────────────────┘
```

### 各分层职责与核心模块详解

下面结合架构图，对每个分层及其核心模块进行简要介绍：

#### 1. Serving 层（推理前端层）

**核心模块**：`LLM`、`AsyncLLM`

这是 vLLM 对外的门面层，直接面向用户提供推理接口。V0架构下`LLM`类对接`LLMEngine`/`AsyncLLMEngine`；V1架构下`AsyncLLM`作为异步serving服务端，实现了serving与engine的原生异步分离，负责接收请求、输入预处理和结果后处理。

#### 2. Engine 层（引擎层）

Engine层分为Host前台进程和Host后台进程两部分：

**Host前台进程核心模块**：`Processor`、`OutputProcessor`、`EngineCoreClient`

- `Processor`：请求处理器，负责输入预处理和参数校验
- `OutputProcessor`：输出处理器，负责结果解码和格式化
- `EngineCoreClient`：通信客户端抽象类，通过ZMQ与后台EngineCore通信，子类包括`InprocClient`（同进程）、`MPClient`（多进程）、`SyncMPClient`（同步）、`AsyncMPClient`（异步）、`DPAsyncMPClient`（DP外部LB）、`DPLBAsyncMPClient`（DP内部LB）
- `DPCoordinator`：DP协调器进程，当启用数据并行（DP>1）时，收集各EngineCore的负载统计并广播同步信号

**Host后台进程核心模块**：`EngineCore`、`EngineCoreProc`、`DPEngineCoreProc`

- `EngineCore`：推理引擎基类，负责接收前台请求、调度决策和执行推理
- `EngineCoreProc`：ZMQ推理后端进程子类
- `DPEngineCoreProc`：多DP推理后端进程子类

**V0架构兼容模块**：`LLMEngine`、`AsyncLLMEngine`

- `LLMEngine`：V0同步引擎层
- `AsyncLLMEngine`：V0异步引擎层，包装LLMEngine

#### 3. Scheduler 层（调度层）

**核心模块**：`Scheduler`、`KVCacheManager`

Scheduler层位于EngineCore内部，负责请求的调度决策和KV缓存管理。`Scheduler`决定每步执行哪些请求，支持连续批处理；`KVCacheManager`采用PagedAttention技术，实现类似操作系统虚拟内存的页式KV缓存管理，大幅提升显存利用率。

#### 4. Executor 层（执行层）

**核心模块**：`ExecutorBase`、`Executor`、`MultiprocExecutor`、`RayDistributedExecutor`、`UniProcExecutor`、`ExecutorWithExternalLauncher`

Executor层负责管理多加速器Worker，执行闭环推理。`ExecutorBase`是V0架构抽象类；`Executor`是V1架构抽象类；`MultiprocExecutor`基于Python多进程实现单机多卡；`RayDistributedExecutor`基于Ray框架支持跨节点分布式部署；`UniProcExecutor`是单进程执行器；`ExecutorWithExternalLauncher`是外部启动执行器。

#### 5. Worker 层（工作进程层）

**核心模块**：`WorkerWrapperBase`、`RayWorkerWrapper`、`WorkerBase`、`Worker`、`NPUWorker`

Worker层位于device工作进程中，是硬件执行的具体载体。`WorkerWrapperBase`是Worker包装抽象类，用于延迟初始化；`RayWorkerWrapper`是Ray分布式场景下的Worker包装；`WorkerBase`是工作进程抽象类，负责设备初始化、模型加载和单Worker执行推理；`Worker`是GPU工作进程实现；`NPUWorker`是NPU工作进程实现（vLLM-Ascend）。

#### 6. Runner 层（运行时层）

**核心模块**：`ModelRunnerBase`、`GPUModelRunner`、`NPUModelRunner`、`CUDAGraphRunner`

Runner层负责单次模型推理的具体执行。`ModelRunnerBase`是模型运行时抽象类；`GPUModelRunner`是GPU模型运行时，包含`model`（PyTorch模型实例）、`attn_backend`（注意力后端）、`sampler`（采样器）、`graph_runner`（CUDA Graph运行时）等组件；`NPUModelRunner`继承自GPUModelRunner，是NPU模型运行时；`CUDAGraphRunner`负责CUDA Graph的捕获和执行，用于消除Python开销。

#### 7. Model 层（模型仓）

**核心模块**：`ModelRegistry`、`initialize_model`、`get_model_architecture`、`Qwen2ForCausalLM`、`Qwen2Model`

Model层定义了各种大语言模型的具体架构和权重加载。`ModelRegistry`是模型架构注册表，负责匹配模型架构；`initialize_model`和`get_model_architecture`用于模型初始化；`Qwen2ForCausalLM`是面向任务的模型包装类，包含`model`（模型本体）、`lm_head`（投射到vocab维度）、`logits_processor`等；`Qwen2Model`是模型本体，包含`embed_tokens`、`norm`等组件。

#### 8. Loader 层（权重加载层）

**核心模块**：`BaseModelLoader`、`AutoWeightsLoader`

Loader层负责模型权重的加载。`BaseModelLoader`是权重加载抽象类；`AutoWeightsLoader`为模块递归加载权重，通过`module`（要加载权重的PyTorch模块）和`load_weights`方法实现。

#### 9. 注意力后端层

**核心模块**：`AttentionBackend`、`FlashAttentionBackend`、`AttentionImpl`、`FlashAttentionImpl`

注意力后端层提供高效的Attention计算实现。`AttentionBackend`是注意力后端抽象类，通过工厂方法`get_impl_cls`创建具体实现；`FlashAttentionBackend`是FlashAttention后端；`AttentionImpl`是注意力实现抽象类；`FlashAttentionImpl`是FlashAttention具体实现。

---

### 架构演进：从 V0 到 V1

值得注意的是，vLLM 正在经历从 **V0 架构到 V1 架构** 的重大重构：


| 维度       | V0 架构        | V1 架构                        |
| -------- | ------------ | ---------------------------- |
| 进程模型     | 单进程/多线程      | 多进程分离（AsyncLLM + EngineCore） |
| 通信机制     | Python Queue | ZMQ + MessagePack            |
| 调度器      | 同步调度         | 支持异步调度（AsyncScheduler）       |
| KV Cache | 粗粒度管理        | 精细化的 KVCacheManager          |
| 数据并行     | 基础支持         | DPCoordinator 协调的多实例方案       |


本文主要基于 **V1 架构**（v0.10.0+）进行讲解，同时兼顾 V0 的兼容设计。

---

## 四、分层详解

### 4.1 Serving 层：用户接口与请求入口

**职责定位**：Serving 层是 vLLM 对外的**门面（Facade）**，负责接收用户请求、管理分词器、提供高层 API。

#### 4.1.1 LLM 类：用户 API 的统一入口

```python
class LLM:
    """对外接口层 (V0/V1 共用)"""
    +llm_engine: LLMEngine          # 推理引擎实例
    +request_counter: Counter      # 请求 ID 计数器
    +default_sampling_params: SamplingParams  # 默认采样参数
    
    +generate(prompts, sampling_params, ...) -> List[RequestOutput]  # 文本生成
    +chat(messages, sampling_params, ...) -> ChatCompletionResponse  # 对话接口
    +encode(texts, ...) -> List[EmbeddingRequestOutput]  # 编码接口
    +embed(texts, ...) -> List[EmbeddingRequestOutput]   # Embedding 接口
    +score(texts, ...) -> List[ScoringRequestOutput]     # 打分接口
```

**核心职责**：

1. **统一 API 封装**：提供 `generate()`、`chat()`、`encode()`、`embed()`、`score()` 等高层接口，兼容 OpenAI API 风格
2. **参数校验与转换**：验证采样参数、LoRA 配置、多模态输入等
3. **引擎生命周期管理**：通过 `EngineArgs` 创建和配置底层引擎（自动选择 V0/V1）
4. **请求分流与聚合**：将多请求分发到引擎，聚合输出结果

**使用场景**：

- **开发调试**：直接使用 `LLM` 类进行离线推理
- **在线服务**：作为 `api_server.py` 的后端引擎
- **批处理任务**：多 prompt 批量推理

#### 4.1.2 TokenizerGroup：分词器的集中管理

```python
class TokenizerGroup:
    """分词器管理组"""
    +tokenizer_id: str
    +tokenizer: AnyTokenizer                    # 基础分词器
    +lora_tokenizers: LRUCache[int, AnyTokenizer]  # LoRA 分词器缓存
    +enable_lora: bool
    +max_input_length: Optional[int]
    
    +get_lora_tokenizer(lora_request) -> AnyTokenizer  # 获取 LoRA 分词器
    +encode(prompt, ...) -> list[int]         # 文本编码
    +decode(tokens, ...) -> str               # Token 解码
```

**设计亮点**：

- **多模型分词器管理**：支持基础模型 + 多个 LoRA 适配器，每个适配器可有自己的分词器
- **LRU 缓存机制**：避免频繁创建销毁分词器对象
- **输入长度校验**：自动检查输入是否超过最大长度限制

**架构意义**：分词器是大模型推理的**前置依赖**，但其加载耗时（通常数秒）且内存占用大。集中管理可以避免重复加载，提升资源利用率。

---

### 4.2 Engine 层：推理引擎的核心控制

**职责定位**：Engine 层是 vLLM 的**大脑**，负责请求的接收、预处理、调度、执行协调和结果后处理。

V1 架构将 Engine 层进一步拆分为**客户端（AsyncLLM）和服务端（EngineCore）**，通过进程间通信（IPC）实现隔离。

#### 4.2.1 AsyncLLM：异步引擎客户端（V1）

```python
class AsyncLLM:
    """异步引擎客户端 (V1)"""
    +vllm_config: VllmConfig
    +engine_core_client: EngineCoreClient      # 与 EngineCore 通信
    +processor: Processor                      # 输入处理器
    +output_processor: OutputProcessor         # 输出处理器
    +stat_logger_manager: StatLoggerManager    # 统计日志
    
    +add_request(...) -> RequestOutputCollector  # 添加请求到 EngineCore
    +generate(...) -> AsyncGenerator[RequestOutput]  # 流式生成
    +abort_request(request_id)                 # 中止请求
```

**核心流程**：

1. **请求接收**：`add_request()` 接收用户请求
2. **输入处理**：`Processor` 对输入进行 Tokenizing、参数校验、格式转换
3. **请求发送**：通过 `EngineCoreClient` 发送 `EngineCoreRequest` 给 EngineCore
4. **输出接收**：从 `EngineCoreClient` 获取 `EngineCoreOutput`
5. **后处理**：`OutputProcessor` 将引擎输出转换为用户友好的 `RequestOutput`

**异步优势**：

- **非阻塞**：基于 `asyncio`，支持并发处理多个请求
- **流式输出**：通过 `AsyncGenerator` 实现逐 Token 输出
- **高吞吐**：客户端和服务端可独立扩展

#### 4.2.2 EngineCore：引擎核心服务端（V1）

```python
class EngineCore:
    """引擎核心服务端进程 (V1)"""
    +vllm_config: VllmConfig
    +model_executor: Executor                 # 模型执行器
    +scheduler: Scheduler                     # 请求调度器
    +kv_cache_manager: KVCacheManager        # KV 缓存管理器
    +structured_output_manager: StructuredOutputManager  # 结构化输出管理
    
    +add_request(request: EngineCoreRequest)  # 接收请求
    +step() -> tuple[dict[int, EngineCoreOutputs], bool]  # 执行推理步
```

**核心职责**：

1. **请求管理**：维护待处理请求队列
2. **调度决策**：每步调用 `Scheduler.schedule()` 决定执行哪些请求
3. **执行协调**：调用 `Executor.execute_model()` 执行模型推理
4. **结果处理**：处理模型输出，更新请求状态
5. **缓存管理**：与 `KVCacheManager` 协作管理显存

**进程隔离的价值**：

- **故障隔离**：EngineCore 崩溃不会导致前端服务中断
- **资源隔离**：Python GIL 限制被突破，充分利用多核 CPU
- **独立扩展**：EngineCore 可独立部署，支持 K8s 水平扩展

#### 4.2.3 Processor：输入处理器（V1）

```python
class Processor:
    """请求处理器 (V1)"""
    +vllm_config: VllmConfig
    +input_preprocessor: InputPreprocessor     # 输入预处理器
    +tokenizer: TokenizerGroup                # 分词器
    
    +process_inputs(...) -> EngineCoreRequest  # 处理输入，生成引擎请求
    
    -_validate_logprobs(params)               # 校验 logprobs 参数
    -_validate_sampling_params(params, ...)     # 校验采样参数
    -_validate_logit_bias(params)             # 校验 logit bias
    -_validate_structured_output(params)      # 校验结构化输出
    -_validate_lora(lora_request)             # 校验 LoRA 配置
```

**处理流程**：

1. **参数校验**：检查采样参数、LoRA 配置、结构化输出约束的合法性
2. **输入预处理**：调用 `InputPreprocessor.preprocess()` 进行 Tokenizing
3. **格式转换**：将高层请求转换为 `EngineCoreRequest` 数据对象

**设计意义**：将输入处理逻辑从引擎核心剥离，使得：

- **职责单一**：EngineCore 专注调度与执行，不处理复杂输入逻辑
- **可测试性**：输入处理逻辑可独立单元测试
- **可扩展性**：易于添加新的输入类型（如新的多模态格式）

#### 4.2.4 EngineCoreClient：进程间通信桥梁

V1 架构使用 **ZMQ（ZeroMQ）** 作为进程间通信机制，`EngineCoreClient` 是通信客户端的抽象：

```python
abstract class EngineCoreClient:
    """用于跟 EngineCore 进行通信的客户端代理"""
    {abstract} +send_request(request: EngineCoreRequest)
    {abstract} +get_output(engine_rank: int) -> EngineCoreOutputs
    {abstract} +shutdown()
    +make_client(...) -> EngineCoreClient  # 工厂方法
```

**实现类型**：


| 客户端类型               | 适用场景        | 特点                      |
| ------------------- | ----------- | ----------------------- |
| `InprocClient`      | 单进程开发调试     | EngineCore 在同一进程，直接方法调用 |
| `SyncMPClient`      | 同步 LLM 接口   | 基于同步队列的阻塞式通信            |
| `AsyncMPClient`     | 异步 AsyncLLM | 基于 `asyncio` 队列的非阻塞通信   |
| `DPAsyncMPClient`   | K8s 多实例部署   | 支持外部负载均衡，每客户端连特定实例      |
| `DPLBAsyncMPClient` | 本机多进程       | 客户端内部负载均衡，无需外部 LB       |


**数据序列化**：使用 **MessagePack** 对 `EngineCoreRequest`/`EngineCoreOutput` 进行高效序列化，兼顾速度和兼容性。

#### 4.2.5 DPCoordinator：数据并行协调器（DP>1）

当配置数据并行（Data Parallel, DP>1）时，vLLM 会启动一个独立的 **DPCoordinator** 进程：

```python
class DPCoordinator:
    """数据并行协调器进程"""
    +proc: multiprocessing.Process           # 协调器进程
    +stats_publish_address: str               # 统计发布地址
    
    +get_stats_publish_address() -> str
    +get_engine_socket_addresses() -> tuple[str, str]
```

**核心职责**：

1. **负载统计收集**：汇总各 EngineCore 的等待队列长度、运行中请求数
2. **波次同步**：广播请求波次（Wave）同步信号，协调多实例步调一致
3. **状态协调**：协调各 EngineCore 的运行/暂停状态

**负载均衡模式**：

- **外部 LB（`DPAsyncMPClient`）**：适用于 Kubernetes 部署，每个 Pod 一个 EngineCore，外部负载均衡器（如 Nginx、K8s Service）分发请求
- **内部 LB（`DPLBAsyncMPClient`）**：适用于本机多进程，客户端内部根据负载统计自动选择目标 EngineCore

---

### 4.3 Executor 层：分布式执行调度

**职责定位**：Executor 层负责**管理多个 Worker 进程/线程**，协调分布式推理，屏蔽底层并行细节。

```python
abstract class Executor:
    """执行器抽象 (V1)"""
    +vllm_config: VllmConfig
    +model_config: ModelConfig
    +parallel_config: ParallelConfig
    +uses_ray: bool
    
    +collective_rpc(method, timeout, args, kwargs) -> List[Any]  # 集合通信
    +determine_available_memory() -> List[int]                  # 探测可用内存
    +get_kv_cache_specs() -> List[Dict[str, KVCacheSpec]]        # 获取 KV 缓存规格
    +initialize_from_config(kv_cache_configs)                    # 初始化缓存
    {abstract} +execute_model(execute_model_req) -> ModelRunnerOutput  # 执行模型
```

#### 4.3.1 MultiprocExecutor：多进程执行器

```python
class MultiprocExecutor:
    """多进程执行器 (V1)"""
    +workers: List[ProcessWorkerWrapper]      # Worker 进程包装器列表
    +zmq_context: zmq.Context                # ZMQ 上下文
    +failure_callback: FailureCallback        # 故障回调
    
    +collective_rpc(method, ...) -> List[Any]  # 向所有 Worker 广播 RPC
    +execute_model(execute_model_req) -> ModelRunnerOutput
    +_start_workers()                          # 启动 Worker 进程
    +_monitor_workers()                        # 监控 Worker 健康状态
```

**工作机制**：

1. **Worker 启动**：根据 `parallel_config` 启动多个 Worker 子进程
2. **RPC 分发**：`collective_rpc()` 将方法调用广播给所有 Worker
3. **结果聚合**：收集各 Worker 的执行结果
4. **故障处理**：监控 Worker 进程，异常时触发故障回调

**适用场景**：单机多卡（Tensor Parallelism / Pipeline Parallelism）。

#### 4.3.2 RayDistributedExecutor：Ray 分布式执行器

```python
class RayDistributedExecutor:
    """Ray 分布式执行器 (V1)"""
    +workers: List[RayWorkerWrapper]          # Ray Actor 列表
    +ray_cluster: RayCluster                  # Ray 集群管理
    
    +_init_ray_cluster()                      # 初始化 Ray 集群
    +_start_ray_workers()                     # 启动 Ray Worker Actor
```

**特点**：

- **跨节点扩展**：基于 Ray 实现多机分布式推理
- **动态资源调度**：利用 Ray 的资源管理动态分配 GPU
- **容错能力**：Ray 内置故障检测和 Actor 重启机制

---

### 4.4 Scheduler 层：请求调度与缓存管理

**职责定位**：Scheduler 层是 vLLM 的**调度中枢**，决定**哪些请求在何时执行**，并管理**KV Cache 和 Encoder Cache**。

这是 vLLM 最核心的创新层，**PagedAttention** 技术就在此实现。

```python
class Scheduler:
    """调度器实现 (V1)"""
    +vllm_config: VllmConfig
    +kv_cache_manager: KVCacheManager          # KV 缓存管理器
    +encoder_cache_manager: EncoderCacheManager  # 编码器缓存管理器
    +request_queue: RequestQueue               # 请求队列
    +structured_output_manager: StructuredOutputManager
    
    +schedule() -> SchedulerOutput             # 调度决策
    +update_from_output(scheduler_output, model_output)  # 更新状态
    +add_request(request)                      # 添加新请求
    +abort_request(request_id)                 # 中止请求
```

#### 4.4.1 调度策略详解

Scheduler 每步执行以下子调度：

```python
-_schedule_running()    # 1. 调度运行中请求（连续批处理）
-_schedule_waiting()    # 2. 调度等待队列请求（新请求或预empted）
-_schedule_swapped()    # 3. 调度被交换到 CPU 的请求
```

**调度决策考虑因素**：

1. **显存预算**：检查 KV Cache 可用空间
2. **请求优先级**：支持优先级队列
3. **Token 预算**：控制每步生成 Token 数，避免 OOM
4. **前缀匹配**：利用 Prefix Cache 命中优化
5. **连续批处理**：动态合并请求批次，最大化 GPU 利用率

#### 4.4.2 KVCacheManager：精细化的 KV 缓存管理

```python
class KVCacheManager:
    """KV 缓存管理器 (V1)"""
    +kv_cache_config: KVCacheConfig
    +block_pool: BlockPool                     # 物理块池
    +kv_connector: KVConnectorBase_V1          # KV 连接器（用于分布式传输）
    
    +allocate_slots(request, num_tokens) -> AllocStatus  # 分配缓存槽位
    +free_slots(request)                        # 释放缓存槽位
    +get_kv_cache_profile() -> Dict             # 获取缓存使用画像
```

**PagedAttention 核心机制**：

传统的 KV Cache 为每个请求分配**连续的大块显存**，即使只生成几个 Token 也会浪费大量空间。vLLM 借鉴操作系统**虚拟内存**思想：

1. **物理块（Block）**：将显存划分为固定大小的块（默认 16 tokens）
2. **逻辑块表**：每个请求维护逻辑块到物理块的映射表
3. **按需分配**：根据实际生成长度动态分配物理块
4. **块共享**：不同请求可共享相同的物理块（如 Prefix Cache 命中时）
5. **块回收**：请求完成后回收物理块到空闲池

**分配状态（AllocStatus）**：

- `OK`：分配成功，请求可以执行
- `LATER`：当前资源不足，建议稍后重试
- `NEVER`：请求超出最大容量，永远无法执行（如输入过长）

#### 4.4.3 EncoderCacheManager：编码器缓存管理

针对多模态模型（如 LLaVA、Qwen-VL），EncoderCacheManager 管理视觉编码器的中间结果缓存：

```python
class EncoderCacheManager:
    """编码器缓存管理器 (V1)"""
    +encoder_budget: int                       # 编码器缓存预算
    +encoder_cache: Dict                       # 编码结果缓存
    
    +allocate_slots(request, num_tokens) -> AllocStatus
    +_evict_if_needed()                         # 必要时驱逐旧缓存
```

**优化价值**：视觉编码器（如 ViT）计算代价高，缓存编码结果可避免重复计算，尤其对多轮对话中的重复图片至关重要。

---

### 4.5 Worker 层：硬件抽象与工作进程

**职责定位**：Worker 层是**硬件执行的具体载体**，负责设备初始化、模型加载、模型执行。

```python
abstract class WorkerBase:
    """工作器基类 (V1)"""
    +vllm_config: VllmConfig
    +model_runner: GPUModelRunner|XPUModelRunner|TPUModelRunner  # 模型运行器
    +kv_cache_manager: KVCacheManager                         # 本地 KV 缓存管理
    +device: torch.device
    
    +execute_model(execute_model_req) -> ModelRunnerOutput     # 执行模型
    +get_model() -> nn.Module                                   # 获取模型实例
    +initialize_from_config(kv_cache_configs)                   # 初始化配置
    +determine_available_memory() -> int                        # 探测可用显存
    +get_kv_cache_spec() -> Dict[str, KVCacheSpec]              # 获取缓存规格
    
    {abstract} +init_device()                                   # 初始化设备
    {abstract} +load_model()                                    # 加载模型
    {abstract} +compile_or_warm_up_model()                      # 编译/预热
```

#### 4.5.1 GPUWorker：CUDA 硬件工作器

```python
class GPUWorker:
    """GPU 工作器 (V1)"""
    +gpu_model_runner: GPUModelRunner         # GPU 模型运行器
    +gpu_memory_monitor: GPUMemoryMonitor      # GPU 内存监控
    
    +init_device()                              # 初始化 CUDA 上下文
    +load_model()                               # 加载模型到 GPU
    +compile_or_warm_up_model()                 # CUDA Graph 捕获/预热
    +execute_model(...) -> ModelRunnerOutput
    +determine_available_memory() -> int
    
    -_init_cuda_context()                       # 初始化 CUDA 设备上下文
    -_warm_up_gpu()                            # GPU 热身，避免冷启动延迟
```

**核心工作**：

1. **CUDA 上下文初始化**：设置 GPU 设备、CUDA Stream、NCCL 通信组
2. **模型加载**：调用 Loader 加载模型权重，分配到 GPU 显存
3. **编译优化**：捕获 CUDA Graph，减少内核启动开销
4. **模型执行**：接收 `execute_model_req`，调用 `ModelRunner` 执行推理

#### 4.5.2 NPUWorker：昇腾 NPU 适配（vLLM-Ascend）

```python
class NPUWorker:
    """NPU 工作器 (vLLM-Ascend)"""
    +npu_model_runner: NPUModelRunner         # NPU 模型运行器
    +cann_context: CANNContext                 # CANN 运行时上下文
    
    +init_device()                              # 初始化 NPU 上下文
    +load_model()                               # 加载模型到 NPU
    +compile_or_warm_up_model()                 # 算子编译/预热
    +execute_model(...) -> ModelRunnerOutput
    
    -_init_npu_context()                        # 初始化 NPU 设备上下文
    -_init_cann_ops()                          # 初始化 CANN 算子库
    -_warm_up_npu()                           # NPU 热身
```

**架构意义**：Worker 层的硬件抽象设计使得 vLLM 可以**无缝适配异构硬件**：

- **统一接口**：所有 Worker 实现相同的 `WorkerBase` 接口
- **硬件隔离**：设备相关代码封装在 Worker 内部，上层无感知
- **并行扩展**：新增硬件支持只需实现对应的 Worker 子类

---

### 4.6 Runner 层：模型执行引擎

**职责定位**：Runner 层负责**单次模型推理的具体执行**，包括 Attention 计算、采样、KV Cache 读写等。

Runner 层与 Worker 层紧密耦合，每个 Worker 包含一个对应的 ModelRunner 实例。

以 `GPUModelRunner` 为例：

```python
class GPUModelRunner:
    """GPU 模型运行器"""
    +model: nn.Module                          # 模型实例
    +attention_backend: AttentionBackend       # Attention 后端（FlashAttention/XFormers）
    +kv_cache: List[torch.Tensor]              # KV Cache 张量
    
    +execute_model(execute_model_req) -> ModelRunnerOutput
    
    -_prepare_input_tensors(...)               # 准备输入张量
    -_execute_attention(...)                   # 执行 Attention 计算
    -_sample_from_logits(...)                  # 从 logits 采样
    -_update_kv_cache(...)                     # 更新 KV Cache
```

**执行流程**：

1. **输入准备**：将 `execute_model_req` 转换为模型输入张量
2. **模型前向**：调用模型 `forward()`，执行 Transformer 计算
3. **Attention 计算**：使用配置的后端（FlashAttention、XFormers 等）计算注意力
4. **采样解码**：从输出 logits 采样生成下一个 Token
5. **KV 更新**：将新的 Key/Value 写入 KV Cache
6. **结果封装**：返回 `ModelRunnerOutput`

---

### 4.7 Modeling 层：模型架构定义

**职责定位**：Modeling 层定义**各种大模型架构的具体实现**，如 Llama、Qwen、GPT、Mistral 等。

这是 vLLM 与 Hugging Face Transformers 最紧密交互的层级。vLLM 通常继承 HF 的模型定义，添加 vLLM 特定的优化：

```python
# 以 Llama 为例
class LlamaForCausalLM(nn.Module):
    """Llama 模型架构定义"""
    +model: LlamaModel
    +lm_head: nn.Linear                        # 语言模型头
    
    +forward(input_ids, positions, kv_caches, ...):
        hidden_states = self.model(input_ids, positions, kv_caches, ...)
        logits = self.lm_head(hidden_states)
        return logits
```

**关键优化点**：

1. **PagedAttention 集成**：模型 `forward` 支持传入 `kv_caches` 参数，与 Scheduler 的块管理协同
2. **算子融合**：使用 FlashAttention、Fused MLP 等融合算子加速
3. **量化支持**：集成 AWQ、GPTQ、FP8 等量化方案
4. **LoRA 适配**：支持运行时加载 LoRA 权重

---

### 4.8 Loader 层：模型加载与初始化

**职责定位**：Loader 层负责**模型权重的加载、格式转换、量化解包**等。

```python
abstract class ModelLoader:
    """模型加载器基类"""
    +load_config: LoadConfig
    
    {abstract} +download_model(model_config)     # 下载模型
    {abstract} +load_weights(model, model_config)  # 加载权重
    +load_model(vllm_config, model_config) -> nn.Module  # 完整加载流程
```

**实现类型**：


| 加载器类型                | 适用场景               | 特点                    |
| -------------------- | ------------------ | --------------------- |
| `DefaultLoader`      | 标准 HuggingFace 格式  | 支持 safetensors、bin 格式 |
| `BitsAndBytesLoader` | 8bit/4bit 量化模型     | 集成 bitsandbytes 库     |
| `GGUFLoader`         | GGUF 格式（llama.cpp） | 支持 Q4_K_M、Q5_K_S 等量化  |


**加载流程**：

1. **模型下载**：从 HuggingFace Hub 或本地路径获取权重文件
2. **权重加载**：解析权重文件，加载到内存
3. **格式转换**：将权重转换为目标设备格式（FP16/BF16/FP8）
4. **量化解包**：如果是量化格式，执行反量化或运行时解包
5. **模型绑定**：将权重绑定到模型参数
6. **设备迁移**：将模型移动到目标设备（GPU/NPU/TPU）

---

## 五、数据流转全景图

为了更直观地理解 vLLM 的工作流程，以下是**单次推理请求的完整数据流转**：

```
用户请求
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 1. Serving 层                                               │
│    LLM.generate(prompt)                                      │
│    └── TokenizerGroup.encode(prompt) → token_ids             │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 2. Engine 层 - 客户端 (AsyncLLM)                              │
│    Processor.process_inputs()                                │
│    └── 参数校验、格式转换                                     │
│    └── EngineCoreRequest(request_id, token_ids, ...)         │
└──────────────────────────────────────────────────────────────┘
    │
    ▼  ZMQ 序列化传输 (MessagePack)
┌──────────────────────────────────────────────────────────────┐
│ 3. Engine 层 - 服务端 (EngineCore)                            │
│    add_request(EngineCoreRequest)                            │
│    step()                                                    │
│    └── Scheduler.schedule() → 决定执行批次                    │
│    └── Executor.execute_model(execute_model_req)             │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 4. Executor 层                                               │
│    collective_rpc("execute_model", ...)                      │
│    └── 广播到所有 Worker                                     │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 5. Worker 层 (以 GPUWorker 为例)                              │
│    execute_model(execute_model_req)                          │
│    └── ModelRunner.execute_model()                           │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 6. Runner 层 + Modeling 层                                     │
│    model.forward(input_ids, kv_caches, ...)                  │
│    └── AttentionBackend.execute()                           │
│    └── Sampling → new_token_id                              │
│    └── 更新 KV Cache                                        │
│    └── ModelRunnerOutput(new_token_ids, ...)                │
└──────────────────────────────────────────────────────────────┘
    │
    ▼  结果聚合返回
┌──────────────────────────────────────────────────────────────┐
│ 7. 逆向流程：Worker → Executor → EngineCore                   │
│    └── EngineCoreOutput(new_token_ids, ...)                  │
└──────────────────────────────────────────────────────────────┘
    │
    ▼  ZMQ 序列化传输
┌──────────────────────────────────────────────────────────────┐
│ 8. Engine 层 - 客户端 (AsyncLLM)                              │
│    OutputProcessor.process_outputs()                         │
│    └── 增量解码、Logprob 计算                                 │
│    └── RequestOutput(tokens, text, ...)                      │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ 9. Serving 层                                                │
│    LLM 返回结果给用户                                        │
└──────────────────────────────────────────────────────────────┘
```

---

## 六、总结

### 6.1 架构设计亮点

通过本文的逐层剖析，我们可以总结出 vLLM 架构的**核心设计哲学**：


| 设计原则     | 体现                              | 价值                   |
| -------- | ------------------------------- | -------------------- |
| **分层解耦** | 8 层架构各司其职，通过明确接口交互              | 易于理解、测试、扩展           |
| **进程隔离** | AsyncLLM 与 EngineCore 分离，ZMQ 通信 | 故障隔离、突破 GIL、独立扩展     |
| **硬件抽象** | WorkerBase 统一接口，多硬件支持           | GPU/NPU/TPU/CPU 无缝切换 |
| **精细缓存** | PagedAttention + KVCacheManager | 显存利用率最大化             |
| **动态调度** | Scheduler 连续批处理 + 优先级队列         | 吞吐量最大化               |
| **配置驱动** | VllmConfig 统一配置，EngineArgs 工厂创建 | 灵活配置、易于管理            |


### 6.2 适用场景指引


| 场景     | 关键层次                       | 关注要点                                  |
| ------ | -------------------------- | ------------------------------------- |
| 离线批处理  | Serving + Engine           | 批量大小、采样参数                             |
| 在线服务部署 | Engine + Executor          | 进程隔离、负载均衡                             |
| 性能调优   | Scheduler + Worker         | Batch size、KV Cache、Attention Backend |
| 长上下文支持 | Scheduler + KVCacheManager | Block size、Prefix Cache               |
| 新硬件适配  | Worker + Platform          | Device 初始化、算子实现                       |
| 新模型接入  | Modeling + Loader          | 模型架构、权重格式                             |


### 6.3 延伸阅读建议

如果你希望深入某个具体层次，建议的阅读路径：

1. **Serving 层**：`vllm/entrypoints/llm.py`、`vllm/entrypoints/openai/`
2. **Engine 层**：`vllm/v1/engine/` 目录下所有文件
3. **Scheduler 层**：`vllm/v1/core/scheduler.py`、`kv_cache_manager.py`
4. **Worker 层**：`vllm/v1/worker/` 目录，关注 `gpu_worker.py`
5. **Runner 层**：`vllm/v1/worker/gpu_model_runner.py`
6. **PagedAttention**：`vllm/attention/` 目录

### 6.4 写在最后

理解 vLLM 的架构，不仅仅是学习一个开源项目的设计，更是理解**大规模 LLM 推理系统**的通用范式：

- 如何在高吞吐与低延迟之间权衡？
- 如何在资源受限下最大化利用率？
- 如何在多硬件、多场景下保持灵活性？

这些问题的答案，不仅适用于 vLLM，也适用于任何类似的推理系统设计与优化。

希望本文能帮助你建立起 vLLM 的完整架构视图，在日常开发和问题排查中做到**"既见树木，又见森林"**。

---

**参考资料**：

- [vLLM 官方文档](https://docs.vllm.ai/)
- [vLLM GitHub 仓库](https://github.com/vllm-project/vllm)
- [PagedAttention 论文 (SOSP 2023)](https://arxiv.org/abs/2309.06180)
- [vLLM-Ascend 项目](https://github.com/vllm-project/vllm-ascend)

---

*本文基于 vLLM v0.10.0+ 版本架构进行分析，部分内容可能随版本迭代而变化。如有错误或遗漏，欢迎指正交流。*