#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include <asm/unistd.h>
#include <sched.h>

void verify_correctness(double *C, double *D, int dim)
{
    double epsilon = 1e-9;
    for (int i = 0; i < dim; i++)
    {
        for (int j = 0; j < dim; j++)
        {
            if (fabs(C[i * dim + j] - D[i * dim + j]) > epsilon)
            {
                printf("%f & %f at (%d %d)\n", C[i * dim + j], D[i * dim + j], i, j);
                printf("The two matrices are NOT identical\n");
                return;
            }
        }
    }
    printf("The matrix operation is correct!\n");
    return;
}

// Naive Matrix Transpose
void naiveMatrixTranspose(double *matrix, double *transpose, int size)
{
    for (int i = 0; i < size; i++)
    {
        for (int j = 0; j < size; j++)
        {
            // printf("reading [%d][%d] nd writing [%d][%d]\n",i,j,j,i);
            transpose[j * size + i] = matrix[i * size + j];
        }
    }
}

// Cache-Aware tiled Matrix Transpose
void tiledMatrixTranspose(double *matrix, double *transpose, int size, int blockSize)
{
    for (int i = 0; i < size; i += blockSize)
    {
        for (int j = 0; j < size; j += blockSize)
        {
            int curr_block_k = i + blockSize;
            int curr_block_l = j + blockSize;

            curr_block_k = (curr_block_k > size) ? size : curr_block_k;
            curr_block_l = (curr_block_l > size) ? size : curr_block_l;

            for (int k = i; k < curr_block_k; k++)
            {

                for (int l = j; l < curr_block_l; l++)
                {
                    transpose[l * size + k] = matrix[k * size + l];
                }
            }
        }
    }
}

// Prefetch Matrix Transpose
void prefetchMatrixTranspose(double *matrix, double *transpose, int size)
{
    int prefetchStride = 16;
    for (int i = 0; i < size; i++)
    {
        for (int j = 0; j < size; j++)
        {
            // printf("reading [%d][%d] nd writing [%d][%d]\n",i,j,j,i);
            _mm_prefetch(&matrix[i * size + j + prefetchStride], _MM_HINT_T0);
            _mm_prefetch(&transpose[(j + prefetchStride) * size + i], _MM_HINT_T0);

            transpose[j * size + i] = matrix[i * size + j];
        }
    }
}

// Tiled Prefetch Matrix Transpose
void tiledPrefetchedMatrixTranspose(double *matrix, double *transpose, int size, int blockSize)
{
    int prefetchStride = 16;

    for (int i = 0; i < size; i += blockSize)
    {
        for (int j = 0; j < size; j += blockSize)
        {
            int curr_block_k = i + blockSize;
            int curr_block_l = j + blockSize;

            curr_block_k = (curr_block_k > size) ? size : curr_block_k;
            curr_block_l = (curr_block_l > size) ? size : curr_block_l;

            for (int k = i; k < curr_block_k; k++)
            {
                for (int l = j; l < curr_block_l; l++)
                {
                    if (l + prefetchStride < size)
                    {
                        _mm_prefetch((const char *)&matrix[k * size + (l + prefetchStride)], _MM_HINT_T0);
                        _mm_prefetch((const char *)&transpose[(l + prefetchStride) * size + k], _MM_HINT_T0);
                    }

                    transpose[l * size + k] = matrix[k * size + l];
                }
            }
        }
    }
}

static long perf_event_open(struct perf_event_attr *hw_event, pid_t pid, int cpu, int group_fd_for_cache_misses, unsigned long flags)
{
    return syscall(__NR_perf_event_open, hw_event, pid, cpu, group_fd_for_cache_misses, flags);
}
void calculateMPKI(int taskNo, double *matrix, double *transpose, int size, int blockSize)
{
    struct perf_event_attr pe_for_cache_misses;
    long long cache_misses_count;
    int fd_for_cache_misses;

    memset(&pe_for_cache_misses, 0, sizeof(struct perf_event_attr));
    pe_for_cache_misses.type = PERF_TYPE_HW_CACHE;
    pe_for_cache_misses.size = sizeof(struct perf_event_attr);
    pe_for_cache_misses.config = PERF_COUNT_HW_CACHE_L1D |
                                 (PERF_COUNT_HW_CACHE_OP_READ << 8) |
                                 (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);
    pe_for_cache_misses.disabled = 1;
    pe_for_cache_misses.exclude_kernel = 1;
    pe_for_cache_misses.exclude_hv = 1;

    fd_for_cache_misses = perf_event_open(&pe_for_cache_misses, 0, -1, -1, 0);
    if (fd_for_cache_misses == -1)
    {
        perror("perf_event_open");
    }

    int fd;
    long long count;
    struct perf_event_attr pe;

    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = PERF_COUNT_HW_INSTRUCTIONS;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;

    fd = perf_event_open(&pe, 0, -1, -1, 0);
    if (fd == -1)
    {
        perror("perf_event_open");
    }
    ioctl(fd_for_cache_misses, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd_for_cache_misses, PERF_EVENT_IOC_ENABLE, 0);

    ioctl(fd, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);

    // This is the function for which we measure the MPKIs
    switch (taskNo)
    {
    case 1:
        printf("calculating MPKI for naive algo....\n");
        naiveMatrixTranspose(matrix, transpose, size);
        break;
    case 2:
        printf("calculating MPKI for tiled algo....\n");
        tiledMatrixTranspose(matrix, transpose, size, blockSize);
        break;
    case 3:
        printf("calculating MPKI for prefetch algo....\n");
        prefetchMatrixTranspose(matrix, transpose, size);
        break;
    case 4:
        printf("calculating MPKI for tiled Prefetch algo....\n");
        tiledPrefetchedMatrixTranspose(matrix, transpose, size, blockSize);
        break;
    default:
        printf("Invalid task number.\n");
        break;
    }

    ioctl(fd_for_cache_misses, PERF_EVENT_IOC_DISABLE, 0);
    read(fd_for_cache_misses, &cache_misses_count, sizeof(long long));

    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    read(fd, &count, sizeof(count));

    printf("Total instructions: %lld\n", count);
    printf("L1D cache misses: %lld\n", cache_misses_count);

    // Calculate MPKI
    double MPKI = (double)cache_misses_count * 1000.0 / (double)count;
    printf("MPKI: %.2f\n", MPKI);

    close(fd_for_cache_misses);
    close(fd);
}

double naive(double *matrix, double *transpose, int size)
{
    // Run and time the naive matrix transpose
    clock_t start = clock();
    calculateMPKI(1, matrix, transpose, size, 0);

    clock_t end = clock();
    double time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("Time taken by naive matrix transpose: %f seconds\n", time_taken);

    return time_taken;
}

double tiled(double *matrix, double *transpose, int size, int blockSize)
{
    // Run and time the tiled matrix transpose
    clock_t start = clock();
    calculateMPKI(2, matrix, transpose, size, blockSize);
    clock_t end = clock();
    double time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("Time taken by tiled matrix transpose: %f seconds\n", time_taken);

    return time_taken;
}

double prefetched(double *matrix, double *transpose, int size)
{
    // Run and time the prefetch matrix transpose
    clock_t start = clock();
    calculateMPKI(3, matrix, transpose, size, 0);
    clock_t end = clock();
    double time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("Time taken by prefetch matrix transpose: %f seconds\n", time_taken);

    return time_taken;
}

double tiled_prefetched(double *matrix, double *transpose, int size, int blockSize)
{
    // Run and time the prefetch matrix transpose
    clock_t start = clock();
    calculateMPKI(4, matrix, transpose, size, blockSize);
    clock_t end = clock();
    double time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("Time taken by tiled prefetch matrix transpose: %f seconds\n", time_taken);

    return time_taken;
}

// Function to initialize the matrix with random values
void initializeMatrix(double *matrix, int size)
{
    for (int i = 0; i < size * size; i++)
    {
        matrix[i] = rand() % 100;
    }
}

// Function to initialize the matrix with random values
void initializeResultMatrix(double *matrix, int size)
{
    for (int i = 0; i < size * size; i++)
    {
        matrix[i] = 0.0;
    }
}

int main(int argc, char *argv[])
{
    if (argc != 3)
    {
        fprintf(stderr, "Usage: %s <matrix_size> <block_size>\n", argv[0]);
        return 1;
    }

    int size = atoi(argv[1]);
    int blockSize = atoi(argv[2]);

    // Allocate memory for the matrices
    double *matrix = (double *)malloc(size * size * sizeof(double));
    double *naive_transpose = (double *)malloc(size * size * sizeof(double));
    double *optimized_transpose = (double *)malloc(size * size * sizeof(double));

    // Check if memory allocation was successful
    if (matrix == NULL || naive_transpose == NULL)
    {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    // Seed the random number generator
    srand(time(NULL));

    // Initialize the matrix with random values
    initializeMatrix(matrix, size);

    // Initialize the result matrix with zeros
    initializeResultMatrix(naive_transpose, size);

#ifdef NAIVE
    naive(matrix, naive_transpose, size);

#endif

// TASK 1A
#ifdef OPTIMIZE_TILING
    initializeResultMatrix(optimized_transpose, size);

    double naive_time = naive(matrix, naive_transpose, size);
    double tiled_time = tiled(matrix, optimized_transpose, size, blockSize);

    verify_correctness(naive_transpose, optimized_transpose, size);

    printf("The speedup obtained by blocking is %f\n", naive_time / tiled_time);

#endif

// TASK 1B
#ifdef OPTIMIZE_PREFETCH
    initializeResultMatrix(optimized_transpose, size);

    double naive_time = naive(matrix, naive_transpose, size);
    double prefetched_time = prefetched(matrix, optimized_transpose, size);

    verify_correctness(naive_transpose, optimized_transpose, size);

    printf("The speedup obtained by software prefetching is %f\n", naive_time / prefetched_time);

#endif

// TASK 1C
#ifdef OPTIMIZE_TILING_PREFETCH
    initializeResultMatrix(optimized_transpose, size);

    double naive_time = naive(matrix, naive_transpose, size);
    double prefetched_time = tiled_prefetched(matrix, optimized_transpose, size, blockSize);

    verify_correctness(naive_transpose, optimized_transpose, size);

    printf("The speedup obtained by tiling + software prefetching is %f\n", naive_time / prefetched_time);

#endif

    // Free the allocated memory
    free(matrix);
    free(naive_transpose);
    free(optimized_transpose);

    return 0;
}
