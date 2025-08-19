# Matrix Multiplication Optimization  

## Introduction  

This project focuses on optimizing **matrix transpose** and **2D convolution operations** by leveraging **microarchitectural features**.  

Key optimization areas:  
- **Cache locality improvements**  
- **Software prefetching** using `_mm_prefetch`  
- **SIMD vectorization** with SSE/AVX instructions  
- **Tiling techniques** for spatial and temporal locality  

### Objectives  
- Analyze **L1-D cache behavior** for matrix & convolution operations  
- Implement **software prefetching** to minimize cache misses  
- Apply **SIMD intrinsics** to accelerate computations  
- Combine **tiling + prefetching + SIMD** for maximum performance  
- Measure **execution time, instruction counts, and MPKI** across matrix sizes  

---

## Project Scope  

1. **Matrix Transpose Optimizations**  
   - Naive transpose  
   - Tiling  
   - Software prefetching  
   - Tiling + prefetching  

2. **2D Convolution Optimizations**  
   - Naive convolution  
   - SIMD vectorization  
   - Tiling  
   - Software prefetching  
   - Combined (Tiling + SIMD + Prefetching)  

3. **Performance Evaluation**  
   - Execution time  
   - Instruction counts  
   - L1-D MPKI  
   - Comparison across different matrix, tile, and kernel sizes  

---

## System Design & Implementation  

### Matrix Transpose Optimizations  
- **Naive Transpose** → Sequential column access, high cache misses  
- **Tiled Transpose** → Breaks matrix into tiles for better locality  
- **Software Prefetching** → `_mm_prefetch` loads data into cache early  
- **Tiling + Prefetching** → Combines both for reduced cache misses & faster execution  

### 2D Convolution Optimizations  
- **Naive Convolution** → Baseline sequential access  
- **SIMD Vectorization** → SSE/AVX instructions for parallel ops  
- **Tiling** → Improves cache reuse with smaller tiles  
- **Software Prefetching** → Preloads data to reduce misses  
- **Combined Optimization** → Tiling + SIMD + prefetching → maximum speedup  

---

## Programs Implemented  

| Program | Functionality |
|---------|---------------|
| `naive_transpose.c` | Baseline matrix transpose |
| `tiled_transpose.c` | Tiled matrix transpose |
| `prefetch_transpose.c` | Software-prefetched matrix transpose |
| `tiled_prefetch_transpose.c` | Tiling + prefetching transpose |
| `naive_convolution.c` | Baseline 2D convolution |
| `simd_convolution.c` | SIMD-optimized convolution |
| `tiled_convolution.c` | Tiled convolution |
| `prefetch_convolution.c` | Prefetched convolution |
| `simd_tiled_prefetch_convolution.c` | Combined tiling + SIMD + prefetching |

---

## Tools & Environment  

- **Language:** C  
- **OS:** Linux / Intel x86  
- **Compiler:** GCC (no extra optimization flags)  
- **Libraries / Intrinsics:** `_mm_prefetch`, SSE/AVX  
- **Benchmarking Metrics:** MPKI, instruction counts, execution time  

---
- Reduced **L1-D cache misses** & instruction counts  
- Showcased the impact of **tiling, prefetching, and SIMD** on real workloads  
- Gained practical experience in **microarchitecture-aware programming** for high-performance computing  

---
