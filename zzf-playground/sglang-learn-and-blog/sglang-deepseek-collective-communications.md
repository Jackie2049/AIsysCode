# DeepSeek v2 Attention + MLP 集合通信对比

本文档对比DeepSeek v2中Attention和MLP模块在传统all-reduce模式和reduce scatter模式下的集合通信差异。

## 两种模式的通信对比

| 阶段 | 传统All-Reduce模式 | Reduce Scatter模式 | 关键差异 |
|------|-------------------|------------------|----------|
| prepare_attn | 无通信 | 条件all-gather | 输入状态不同导致 |
| prepare_mlp | tensor_model_parallel_all_reduce | tensor_model_parallel_all_reduce | 相同 |
| MLP内部 | tensor_model_parallel_all_reduce | 跳过all-reduce | use_reduce_scatter=True |
| postprocess | tensor_model_parallel_all_reduce¹ | dp_reduce_scatter_tensor | 聚合 vs 分散 |
| ¹条件依赖 | FlashInfer fusion未启用时 | 始终 | - |
| 总通信次数 | 3次all-reduce | 1次all-reduce + all-gather + reduce scatter | 减少all-reduce次数 |
| Layer输出状态 | FULL (聚合) | SCATTERED (分散) | 数据分布状态 |