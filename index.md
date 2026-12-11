# Systolic Arrays for LLM Inference
 
**Parallel efficiency of prefill vs. decode on a parameterized INT8 accelerator**
 
Raj Methi and Megha Narayanan · 15-418/618, Fall 2026
 
 
## Findings
 
We built an INT8 systolic array in SystemVerilog. We used a cycle model we checked against 493 simulations to scale the results up to a full Llama 3 8B forward step. Then we placed and routed three ways of spending the same 1,024 multipliers on a Kria K26 FPGA, 1 32×32 array, 4 16×16 arrays, or 16 8×8 arrays.
 
Prefill and decode work best on different hardware. The big array is great at prefill and gets through a 512-token prompt twice as fast as the four smaller ones. But in batch-1 decode, it only has one token to work on, so 31 of its 32 rows sit idle and the four 16×16 arrays come out 1.6× faster. The idle rows explain the lack of impact of INT4 weights on the big array, we weren't waiting on memory.
 
Clock was a surprising result. A single multiplier closes timing at 912 MHz, yet the full arrays top out between 331 and 393 MHz. The handicap was two control signals that have to reach every PE on the same clock edge.
 
## Original proposal
 
*The final report covers what changed along the way.*
 
### Summary
 
We're going to build an INT8 systolic array in SystemVerilog, parameterized by size, and simulate with Verilator. A C++ host runtime will drive through a memory model with limited bandwidth. Giving it matrix shapes of a real LLM, we want to see how much of the array's parallelism gets used in prefill, which should be compute-bound, compared with decode, which should be memory-bound. We also want to know whether a fixed amount of compute is better spent on one large array or on several small ones once memory bandwidth and the clock speed the FPGA really reaches are taken into account. For decode, we'll look at how far batching and 4-bit weights alleviate the memory bottleneck, and how KV-cache traffic eats into both as batches and contexts grow. Our baseline is cuBLAS INT8 on the GHC GPUs.
 
### Background
 
Most of the work in LLM inference is matrix multiplication, C = A × B, with activations in A and weights in B, differently shown in 2 phases.
 
In prefill the model reads the whole prompt at once. A has one row per prompt token, so every weight gets reused M times, and the GEMMs are big and compute-bound. Decode is the opposite. It produces one token at a time, so at batch size 1 A has a single row (M = 1) and each INT8 weight does exactly one multiply-accumulate before it's done. Speed is dependent on arrival from memory. Running B sequences together reuses each weight B times, which helps, but attention also has to read each sequence's own KV cache. The cache holds the keys and values of every earlier token.
 
A systolic array is a 2D grid of processing elements (PEs) that pass operands to their neighbors rather than fetching them from a shared memory. Ours is output-stationary. PE (*i*, *j*) owns output C(*i*, *j*) and keeps its running sum in a local 32-bit accumulator, so partial sums never leave the PE. Rows of A flow in from the left and columns of B from the top, each delayed by one cycle per row or column, so A(*i*, *k*) and B(*k*, *j*) meet at PE (*i*, *j*) on cycle *t* = *i* + *j* + *k*.
 
```
          B[k,0]    B[k,1]    B[k,2]      (column j delayed j cycles)
            v         v         v
A[0,k] -> [PE00] -> [PE01] -> [PE02]
            v         v         v
A[1,k] -> [PE10] -> [PE11] -> [PE12]      (row i delayed i cycles)
            v         v         v
A[2,k] -> [PE20] -> [PE21] -> [PE22]
```
 
Each value that enters an *N* × *N* array is used by *N* PEs, so the array does *N*² MACs per cycle while reading only 2*N* bytes. That reuse is the advantage of a systolic array, while also explaining decode's performance.
 
### The challenge
 
Skewing the inputs costs time. PEs far from the top-left corner start late and the ones near it finish early, so a tile of depth *K* on an *N* × *N* array takes about *K* + 2*N* − 2 cycles. That puts utilization near *K* / (*K* + 2*N* − 2) before results are even drained, and small tiles make it worse.
 
Decode, with *M* = 1 only one of the *N* rows has anything to do, so utilization can't exceed 1/*N*, and a fully busy array deals with the rate at which weights arrive. Real layers are also far bigger than the array, which means the host has to tile them and stage operands in on-chip buffers. PEs must stall if it can't load the next tile while the current one computes.
 
 Every step reads all of the weights, about 8 GB at INT8 for an 8B model, and that read is shared across the batch. Each sequence also reads its own KV cache, about 64 KB per token of context at INT8 for Llama 3 8B, or about 256 MB per sequence at 4,096 tokens. At batch 32 with 4,096-token contexts the two are about the same size, and beyond that point batching and weight quantization stop helping much.
 
Splitting a fixed compute budget into smaller, independent arrays reduces reuse, so each MAC needs more bandwidth.
 
| Configuration | PEs | Bytes in per cycle | MACs per byte |
|---|---|---|---|
| 1 × 32×32 | 1024 | 64 | 16 |
| 4 × 16×16 | 1024 | 128 | 8 |
| 16 × 8×8 | 1024 | 256 | 4 |
 
 
Because a systolic array only wires each PE to its neighbors, it shouldn't slow down much as it grows. If it does, we expect the blame to fall on signals that reach every PE, like stall/enable and reset, or on the path that reads results out. We'll measure this from post-place-and-route timing.
 
Our first hypothesis is that the best configuration depends mostly on available bandwidth and on which phase is running, with larger arrays favored for prefill, smaller ones for decode, and clock speed playing a smaller part. The second is that weight-only INT4 roughly doubles decode throughput at small batch sizes and short contexts, with the gain shrinking as KV-cache traffic grows. The experiments below are designed to test both.
 
### Resources
 
The RTL is SystemVerilog, simulated with Verilator, which compiles it into a C++ model. For post-place-and-route Fmax and LUT/DSP usage we'll use AMD Vivado (ECE HH1305 cluster), and in the first week we'll pick one FPGA part with enough DSP blocks for the largest configuration. The GPU baseline runs cuBLAS INT8 on the NVIDIA GPUs in the GHC labs.
 
The workloads are the attention-projection and feed-forward GEMM shapes from an open model of about 8B parameters. Prefill uses *M* of 128, 512 and 2048, and decode sweeps batch sizes from 1 up to 64 in powers of two. Decode also includes attention against the KV cache (*QK*ᵀ, then scores × *V*) at context lengths of 512, 2048 and 8192.
 
 
References:
 
- H. T. Kung, "Why Systolic Architectures?", *IEEE Computer*, 1982.
- N. P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit," ISCA 2017.
- A. Samajdar et al., "SCALE-Sim: Systolic CNN Accelerator Simulator," arXiv, 2018.
- J. Wang, L. Guo, J. Cong, "AutoSA: A Polyhedral Compiler for High-Performance Systolic Arrays on FPGA," FPGA 2021.
- W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023.
- E. Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," ICLR 2023.
 
### Goals and deliverables
 
What we must have (75%):
 
- A  INT8 output-stationary array, from 8×8 up to 32×32, verified against a C++ reference model in Verilator.
- A C++ host runtime that tiles arbitrary matrices, applies the input skew and reads PE-activity counters.
- Cycle counts and utilization for prefill and decode shapes, compared against the *K* / (*K* + 2*N* − 2) prediction, which gives about 94% for *N* = 16 and about 89% for *N* = 32 at *K* = 512.
- A cuBLAS INT8 baseline on the GHC GPUs.
 
What we plan to achieve (100%):
 
- A bandwidth-limited memory model in the harness, with configurable bytes per cycle and latency, that overlaps loading the next tile with computing the current one.
- A roofline analysis of prefill and decode, including how much decode batching recovers.
- A -up vs. -out sweep (1×32×32, 4×16×16 and 16×8×8) at equal total memory bandwidth, combining simulated cycle counts with post-place-and-route Fmax to get throughput.
- An analytical cycle model validated against simulation to within 10%, so we can extrapolate full-size layers.
- Decode with KV-cache attention and weight-only INT4, swept over batch size and context length. The 4-bit weights get unpacked to INT8 before they enter the array, while activations and the KV cache stay INT8.
 
What we hope to achieve (125%):
 
- Running the array on a real FPGA board to measure latency and power.
- A custom CUDA Tensor Core (WMMA) kernel as a second GPU comparison.
- Double-buffered operand buffers and the INT4 unpacker in RTL, replacing their models in the harness.
 
The questions we want to answer:
 
1. How do utilization and throughput differ between prefill and decode, and batching's impact?
2. Is one large array or several smaller ones faster once memory bandwidth and real clock speed are included? Does the answer change between prefill and decode?
3. How much do INT4 weights speed up decode, how does KV-cache traffic limit that gain, and the gain from batching, as batch size and context length grow?
 
We'll report GPU comparisons as a share of each platform's own peak and as position on the roofline rather than raw GOPS, since the GPU has far more hardware. One MAC counts as two operations.
 
 
### Platform
 
Writing the hardware in SystemVerilog and simulating it with Verilator gives us  control over its cycle counts without needing a physical board. Vivado then helps with the scale-up vs. scale-out comparison in real clock speeds and resource limits. cuBLAS on an NVIDIA GPU gives us a production-grade baseline for the same INT8 workloads.
 