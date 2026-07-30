# Graph Report - /Users/sarup/Projects/AIEF  (2026-07-28)

## Corpus Check
- Corpus is ~28,817 words - fits in a single context window. You may not need a graph.

## Summary
- 560 nodes · 966 edges · 33 communities (31 shown, 2 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Community 24
- Community 25
- Community 26
- Community 27
- Community 28
- Community 30
- Community 31

## God Nodes (most connected - your core abstractions)
1. `IBackend` - 51 edges
2. `GradientTape` - 34 edges
3. `Program` - 34 edges
4. `IMemoryAllocator` - 30 edges
5. `make_tensor()` - 23 edges
6. `ContinuousBatchScheduler` - 21 edges
7. `CudaBackend` - 18 edges
8. `Metrics` - 18 edges
9. `TraceSpan` - 18 edges
10. `IRExecutor` - 17 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `dtype_to_string()`  [INFERRED]
  main.cpp → include/mlx_engine/core/types.h
- `main()` --calls--> `dequantize_tensor()`  [INFERRED]
  main.cpp → src/core/quantization.cpp
- `main()` --calls--> `quantize_tensor()`  [INFERRED]
  main.cpp → src/core/quantization.cpp
- `IRExecutor::IRExecutor()` --references--> `IBackend`  [EXTRACTED]
  src/ir/ir_executor.cpp → include/mlx_engine/backend/backend.h
- `main()` --calls--> `is_available`  [EXTRACTED]
  main.cpp → include/mlx_engine/backend/cuda_backend.h

## Import Cycles
- None detected.

## Communities (33 total, 2 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.10
Nodes (49): IBackend, backend_id, dispatch_add, dispatch_fill, dispatch_matmul, dispatch_mul, dispatch_negate, dispatch_relu (+41 more)

### Community 1 - "Community 1"
Cohesion: 0.05
Nodes (35): condition_variable, ContinuousBatchScheduler, avg_wait_time_ms, batch_size, collect, completed_, cv_, execute_batch (+27 more)

### Community 2 - "Community 2"
Cohesion: 0.06
Nodes (36): GradientTape, alloc_grad, allocator_, backward, clear, entries_, grad_store_, gradient (+28 more)

### Community 3 - "Community 3"
Cohesion: 0.05
Nodes (36): map, mutex, string, time_point, vector, Metrics, counters_, export_json (+28 more)

### Community 4 - "Community 4"
Cohesion: 0.08
Nodes (29): map, string, vector, IRGraph, inputs, layers, name, outputs (+21 more)

### Community 5 - "Community 5"
Cohesion: 0.15
Nodes (15): string, map, mutex, Tensor, vector, DType, string, Tensor (+7 more)

### Community 6 - "Community 6"
Cohesion: 0.09
Nodes (23): GgufQuant, GgufParser, dequantize, get_metadata, GGUF_MAGIC, GGUF_VERSION_2, GGUF_VERSION_3, list_tensors (+15 more)

### Community 7 - "Community 7"
Cohesion: 0.07
Nodes (17): CudaBackend, cleanup, cublasHandle_, device_id_, dispatch_add, dispatch_fill, dispatch_matmul, dispatch_mul (+9 more)

### Community 8 - "Community 8"
Cohesion: 0.09
Nodes (19): BufferPtr, DType, string, Tensor, buffer_, dtype_, offset_, shape_ (+11 more)

### Community 9 - "Community 9"
Cohesion: 0.13
Nodes (19): increment, ostream, map, string, vector, Metrics::export_json(), Metrics::export_prometheus(), Metrics::gauge() (+11 more)

### Community 10 - "Community 10"
Cohesion: 0.11
Nodes (21): shared_ptr, string, KernelTuner, backend_, benchmark, cache_, clear_cache, get_config (+13 more)

### Community 11 - "Community 11"
Cohesion: 0.16
Nodes (16): QuantType, Tensor, QuantizedTensor, params, tensor, QuantParams, block_size, scale (+8 more)

### Community 12 - "Community 12"
Cohesion: 0.12
Nodes (14): is_available, string, MetalBackend, dispatch_add, dispatch_fill, dispatch_matmul, dispatch_mul, dispatch_negate (+6 more)

### Community 13 - "Community 13"
Cohesion: 0.13
Nodes (15): map, shared_ptr, string, IRExecutor, allocator_, backend_, bind_shape, clear (+7 more)

### Community 14 - "Community 14"
Cohesion: 0.18
Nodes (9): CpuBackend, dispatch_add, dispatch_fill, dispatch_matmul, dispatch_mul, dispatch_negate, dispatch_relu, dispatch_sum (+1 more)

### Community 15 - "Community 15"
Cohesion: 0.25
Nodes (9): shared_ptr, string, Tensor, vector, IRExecutor::bind_shape(), IRExecutor::get_output(), IRExecutor::IRExecutor(), IRExecutor::resolve_shape() (+1 more)

### Community 16 - "Community 16"
Cohesion: 0.28
Nodes (8): Buffer, allocator, data, device_id, nbytes, shared_ptr, string, free

### Community 18 - "Community 18"
Cohesion: 0.25
Nodes (6): GpuBackend, dispatch_add, dispatch_fill, dispatch_matmul, dispatch_mul, string

### Community 19 - "Community 19"
Cohesion: 0.33
Nodes (5): AddOp, backend_, inputs_, outputs_, vector

### Community 20 - "Community 20"
Cohesion: 0.33
Nodes (5): FillOp, backend_, inputs_, outputs_, value_

### Community 21 - "Community 21"
Cohesion: 0.33
Nodes (4): MatmulOp, backend_, inputs_, outputs_

### Community 22 - "Community 22"
Cohesion: 0.33
Nodes (4): MulOp, backend_, inputs_, outputs_

### Community 23 - "Community 23"
Cohesion: 0.33
Nodes (4): NegateOp, backend_, inputs_, outputs_

### Community 24 - "Community 24"
Cohesion: 0.33
Nodes (4): ReluOp, backend_, inputs_, outputs_

### Community 25 - "Community 25"
Cohesion: 0.33
Nodes (4): SumOp, backend_, inputs_, outputs_

### Community 26 - "Community 26"
Cohesion: 0.33
Nodes (4): TransposeOp, backend_, inputs_, outputs_

### Community 27 - "Community 27"
Cohesion: 0.40
Nodes (4): CpuMemoryAllocator, allocate, free, get_device_id

### Community 30 - "Community 30"
Cohesion: 0.50
Nodes (3): IOperation, evaluate, name

## Knowledge Gaps
- **193 isolated node(s):** `dispatch_add`, `dispatch_mul`, `dispatch_fill`, `dispatch_matmul`, `dispatch_sum` (+188 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `IBackend` connect `Community 0` to `Community 5`, `Community 7`, `Community 10`, `Community 12`, `Community 13`, `Community 14`, `Community 15`, `Community 18`, `Community 19`, `Community 20`, `Community 21`, `Community 22`, `Community 23`, `Community 24`, `Community 25`, `Community 26`?**
  _High betweenness centrality (0.248) - this node is a cross-community bridge._
- **Why does `IRGraph` connect `Community 4` to `Community 0`, `Community 5`, `Community 6`?**
  _High betweenness centrality (0.136) - this node is a cross-community bridge._
- **Why does `TraceSpan` connect `Community 3` to `Community 9`, `Community 5`?**
  _High betweenness centrality (0.113) - this node is a cross-community bridge._
- **What connects `dispatch_add`, `dispatch_mul`, `dispatch_fill` to the rest of the system?**
  _193 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.09976689976689977 - nodes in this community are weakly interconnected._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.05121951219512195 - nodes in this community are weakly interconnected._
- **Should `Community 2` be split into smaller, more focused modules?**
  _Cohesion score 0.06097560975609756 - nodes in this community are weakly interconnected._