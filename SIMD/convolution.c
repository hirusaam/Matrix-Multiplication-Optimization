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

int TILE_SIZE = 8;

void naive_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void tiled_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void simd_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);

void tiled_simd_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void simd_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void tiled_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);
void simd_tiled_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);

/**
 * @brief 		Generates random numbers between values fMin and fMax.
 * @param 		fMin 	lower range
 * @param 		fMax 	upper range
 * @return 		random floating point number
 */
double fRand(double fMin, double fMax)
{

    double f = (double)rand() / RAND_MAX;
    return fMin + f * (fMax - fMin);
}

int min(int a, int b)
{
    return (a < b) ? a : b;
}

/**
 * @brief 		Initialize a matrix of given dimension with random values.
 * @param 		matrix 		pointer to the matrix
 * @param 		rows 		number of rows in the matrix
 * @param 		cols 		number of columns in the matrix
 */
void initialize_kernel(double *matrix, int rows, int cols)
{

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            matrix[i * cols + j] = ceil(fRand(0.0001, 1.0000)); // random values between 0 and 1
        }
    }
}

/**
 * @brief 		Initialize a matrix of given dimension with random values.
 * @param 		matrix 		pointer to the matrix
 * @param 		rows 		number of rows in the matrix
 * @param 		cols 		number of columns in the matrix
 */
void initialize_matrix(double *matrix, int rows, int cols)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            matrix[i * cols + j] = fRand(0.0001, 1.0000); // random values between 0 and 1
        }
    }
}

/**
 * @brief 		Initialize result matrix of given dimension with 0.
 * @param 		matrix 		pointer to the matrix
 * @param 		rows 		number of rows in the matrix
 * @param 		cols 		number of columns in the matrix
 */
void initialize_result_matrix(double *matrix, int rows, int cols)
{

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            matrix[i * cols + j] = 0.0;
        }
    }
}

/**
 * @brief 		Compare if two matrices of same dimension are identical
 * @param 		C 		first matrix to compare
 * @param 		D 		second matrix to compare
 * @param 		dim 	dimension of the matrices
 */
void verify_correctness(double *C, double *D, int dim)
{
    double epsilon = 1e-9;
    for (int i = 0; i < dim; i++)
    {
        for (int j = 0; j < dim; j++)
        {
            if (fabs(C[i * dim + j] - D[i * dim + j]) > epsilon)
            {
                printf("%f & %f at location (%d %d)\n", C[i * dim + j], D[i * dim + j], i, j);
                printf("Matrix convolution is incorrect!\n");
                return;
            }
        }
    }
    printf("Matrix convolution is correct!\n");
    return;
}

double measure_execution_time_and_MPKI(void (*func)(double *, double *, double *, int, int, int), double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size);

int main(int argc, char **argv)
{
    if (argc <= 2)
    {
        printf("Usage: matrix-dimension kernel-size\n\n");
        return 0;
    }

    int dim = atoi(argv[1]);
    int kernel_size = atoi(argv[2]);

    if (argv[3])
        TILE_SIZE = atoi(argv[3]);

    int output_dim = dim - kernel_size + 1;

    // Allocate memory for the input and output images
    double *input_image = (double *)malloc(dim * dim * sizeof(double));
    double *output_image = (double *)malloc(output_dim * output_dim * sizeof(double));
    double *kernel = (double *)malloc(kernel_size * kernel_size * sizeof(double));
    double *optimized_op = (double *)malloc(output_dim * output_dim * sizeof(double));

    // Initialize the input image and kernel
    initialize_matrix(input_image, dim, dim);

    // Initialize the kernel
    initialize_kernel(kernel, kernel_size, kernel_size);

    // Initialize the output image
    initialize_result_matrix(output_image, output_dim, output_dim);

    // Measure execution time and perform naive convolution
    double naive_time = measure_execution_time_and_MPKI(naive_convolution, input_image, output_image, kernel, dim, output_dim, kernel_size);

    // Print the execution times and speedups
    printf("Naive Convolution Time: %f seconds\n", naive_time);

// Measure execution time and perform tiled convolution
#ifdef OPTIMIZE_TILING

    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double tiled_time = measure_execution_time_and_MPKI(tiled_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double tiled_speedup = naive_time / tiled_time;
    printf("Tiled Convolution Time: %f seconds, Speedup: %fx\n", tiled_time, tiled_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

// Measure execution time and perform SIMD convolution
#ifdef OPTIMIZE_SIMD

    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double simd_time = measure_execution_time_and_MPKI(simd_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double simd_speedup = naive_time / simd_time;

    printf("SIMD Convolution Time: %f seconds, Speedup: %fx\n", simd_time, simd_speedup);
    verify_correctness(output_image, optimized_op, output_dim);

#endif

// Measure execution time and perform prefetch convolution
#ifdef OPTIMIZE_PREFETCH

    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double prefetch_time = measure_execution_time_and_MPKI(prefetch_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double prefetch_speedup = naive_time / prefetch_time;
    printf("Prefetch Convolution Time: %f seconds, Speedup: %fx\n", prefetch_time, prefetch_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

#ifdef OPTIMIZE_TILING_SIMD
    initialize_result_matrix(optimized_op, output_dim, output_dim);

    // Measure execution time and perform tiled SIMD convolution
    double tiled_simd_time = measure_execution_time_and_MPKI(tiled_simd_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double tiled_simd_speedup = naive_time / tiled_simd_time;
    printf("Tiled SIMD Convolution Time: %f seconds, Speedup: %fx\n", tiled_simd_time, tiled_simd_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

// Measure execution time and perform SIMD prefetch convolution
#ifdef OPTIMIZE_SIMD_PREFETCH
    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double simd_prefetch_time = measure_execution_time_and_MPKI(simd_prefetch_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double simd_prefetch_speedup = naive_time / simd_prefetch_time;
    printf("SIMD Prefetch Convolution Time: %f seconds, Speedup: %fx\n", simd_prefetch_time, simd_prefetch_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

// Measure execution time and perform tiled prefetch convolution
#ifdef OPTIMIZE_TILING_PREFETCH
    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double tiled_prefetch_time = measure_execution_time_and_MPKI(tiled_prefetch_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double tiled_prefetch_speedup = naive_time / tiled_prefetch_time;
    printf("Tiled Prefetch Convolution Time: %f seconds, Speedup: %fx\n", tiled_prefetch_time, tiled_prefetch_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

// Measure execution time and perform SIMD tiled prefetch convolution
#ifdef OPTIMIZE_TILING_SIMD_PREFETCH
    initialize_result_matrix(optimized_op, output_dim, output_dim);

    double simd_tiled_prefetch_time = measure_execution_time_and_MPKI(simd_tiled_prefetch_convolution, input_image, optimized_op, kernel, dim, output_dim, kernel_size);
    double simd_tiled_prefetch_speedup = naive_time / simd_tiled_prefetch_time;
    printf("SIMD Tiled Prefetch Convolution Time: %f seconds, Speedup: %fx\n", simd_tiled_prefetch_time, simd_tiled_prefetch_speedup);

    verify_correctness(output_image, optimized_op, output_dim);

#endif

    // Free allocated memory
    free(input_image);
    free(output_image);
    free(optimized_op);

    return 0;
}

// Naive convolution implementation
void naive_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    for (int i = 0; i < output_dim; i++)
    {
        for (int j = 0; j < output_dim; j++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < kernel_size; ki++)
            {
                for (int kj = 0; kj < kernel_size; kj++)
                {
                    int x = i + ki;
                    int y = j + kj;
                    sum += input_image[x * dim + y] * kernel[ki * kernel_size + kj];
                }
            }
            output_image[i * output_dim + j] = sum;
        }
    }
}

// Tiled convolution implementation
void tiled_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    int tile_size = TILE_SIZE;
    printf("using tile size %d\n", tile_size);
    int num_tiles = (output_dim + tile_size - 1) / tile_size; // calculate number of tiles
    // printf("numtiles %d\n", num_tiles);

    for (int ti = 0; ti < num_tiles; ti++)
    {
        for (int tj = 0; tj < num_tiles; tj++)
        {
            int tile_start_i = ti * tile_size;
            int tile_start_j = tj * tile_size;
            int tile_end_i = min(tile_start_i + tile_size, output_dim);
            int tile_end_j = min(tile_start_j + tile_size, output_dim);

            for (int i = tile_start_i; i < tile_end_i; i++)
            {
                for (int j = tile_start_j; j < tile_end_j; j++)
                {
                    double sum = 0.0;
                    // printf("---------------------------------\n");
                    for (int ki = 0; ki < kernel_size; ki++)
                    {
                        for (int kj = 0; kj < kernel_size; kj++)
                        {
                            int x = i + ki;
                            int y = j + kj;
                            // printf("adding %d to %d for x\n", ki, i);
                            // printf("adding %d to %d for y\n", kj, j);
                            // printf("will take input elemnt [%d][%d]\n", x, y);
                            sum += input_image[x * dim + y] * kernel[ki * kernel_size + kj];
                        }
                    }
                    // printf("at end calculated sum as %d", sum);
                    output_image[i * output_dim + j] = sum;
                }

                // for (int i = 0; i < output_dim; i++)
                // {
                //     for (int j = 0; j < output_dim; j++)
                //     {
                //         printf("%f ", output_image[i * output_dim + j]);
                //     }
                //     printf("\n");
                // }
            }
        }
    }
}

// SIMD convolution implementation
void simd_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{

    for (int i = 0; i < output_dim; i++)
    {
        for (int j = 0; j < output_dim; j++)
        {
            __m256d sum_vec = _mm256_setzero_pd();

            for (int ki = 0; ki < kernel_size; ki++)
            {
                for (int kj = 0; kj < kernel_size; kj += 4)
                {
                    int x = i + ki;
                    int y = j + kj;

                    __m256d input_vec = _mm256_loadu_pd(&input_image[x * dim + y]);
                    __m256d kernel_vec = _mm256_loadu_pd(&kernel[ki * kernel_size + kj]);

                    __m256d mul_vec = _mm256_mul_pd(input_vec, kernel_vec);

                    sum_vec = _mm256_add_pd(sum_vec, mul_vec);
                }
            }

            double sum_arr[4];
            _mm256_storeu_pd(sum_arr, sum_vec);
            double sum = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];

            output_image[i * output_dim + j] = sum;
        }
    }
}

// Prefetch convolution implementation
void prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    const int prefetch_stride = 64 / sizeof(double); // Prefetch 64 bytes at a time

    for (int i = 0; i < output_dim; i++)
    {
        for (int j = 0; j < output_dim; j++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < kernel_size; ki++)
            {
                for (int kj = 0; kj < kernel_size; kj++)
                {
                    int x = i + ki;
                    int y = j + kj;

                    if (ki < kernel_size - 1)
                    {
                        int next_x = i + ki + 1;
                        int next_y = j + kj;
                        _mm_prefetch((char *)&input_image[next_x * dim + next_y], _MM_HINT_T0);
                    }

                    if (kj < kernel_size - 1)
                    {
                        _mm_prefetch((char *)&kernel[ki * kernel_size + kj + 1], _MM_HINT_T0);
                    }

                    sum += input_image[x * dim + y] * kernel[ki * kernel_size + kj];
                }
            }
            output_image[i * output_dim + j] = sum;

            if (j < output_dim - 1)
            {
                _mm_prefetch((char *)&output_image[i * output_dim + j + 1], _MM_HINT_T0);
            }
        }

        if (i < output_dim - 1)
        {
            _mm_prefetch((char *)&input_image[(i + 1) * dim], _MM_HINT_T1);
        }
    }
}

// Bonus Tasks
// Tiled SIMD convolution implementation
void tiled_simd_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    int tile_size = TILE_SIZE;
    int num_tiles = (output_dim + tile_size - 1) / tile_size;
    // printf("Num of Tiles: %d\n", num_tiles);

    for (int ti = 0; ti < num_tiles; ti++)
    {
        for (int tj = 0; tj < num_tiles; tj++)
        {
            int tile_start_i = ti * tile_size;
            int tile_start_j = tj * tile_size;
            int tile_end_i = min(tile_start_i + tile_size, output_dim);
            int tile_end_j = min(tile_start_j + tile_size, output_dim);

            for (int i = tile_start_i; i < tile_end_i; i++)
            {
                for (int j = tile_start_j; j < tile_end_j; j++)
                {

                    __m256d sum_vec = _mm256_setzero_pd();

                    for (int ki = 0; ki < kernel_size; ki++)
                    {
                        for (int kj = 0; kj < kernel_size; kj += 4)
                        {
                            int x = i + ki;
                            int y = j + kj;

                            __m256d input_vec = _mm256_loadu_pd(&input_image[x * dim + y]);
                            __m256d kernel_vec = _mm256_loadu_pd(&kernel[ki * kernel_size + kj]);

                            __m256d mul_vec = _mm256_mul_pd(input_vec, kernel_vec);

                            sum_vec = _mm256_add_pd(sum_vec, mul_vec);
                        }
                    }

                    double sum_arr[4];
                    _mm256_storeu_pd(sum_arr, sum_vec);
                    double sum = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];

                    output_image[i * output_dim + j] = sum;
                }
            }
        }
    }
}

// SIMD prefetch convolution implementation
void simd_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    int prefetch_distance = 8;

    for (int i = 0; i < output_dim; i++)
    {
        for (int j = 0; j < output_dim; j++)
        {
            if (i + prefetch_distance < output_dim)
            {
                _mm_prefetch((char *)&output_image[(i + prefetch_distance) * output_dim + j], _MM_HINT_T0);
            }
            __m256d sum_vec = _mm256_setzero_pd();

            for (int ki = 0; ki < kernel_size; ki++)
            {
                for (int kj = 0; kj < kernel_size; kj += 4)
                {
                    int x = i + ki;
                    int y = j + kj;

                    if (kj + prefetch_distance < kernel_size)
                    {
                        _mm_prefetch((char *)&input_image[x * dim + (y + prefetch_distance)], _MM_HINT_T0);
                        _mm_prefetch((char *)&kernel[ki * kernel_size + (kj + prefetch_distance)], _MM_HINT_T0);
                    }
                    __m256d input_vec = _mm256_loadu_pd(&input_image[x * dim + y]);
                    __m256d kernel_vec = _mm256_loadu_pd(&kernel[ki * kernel_size + kj]);

                    __m256d mul_vec = _mm256_mul_pd(input_vec, kernel_vec);

                    sum_vec = _mm256_add_pd(sum_vec, mul_vec);
                }
            }

            double sum_arr[4];
            _mm256_storeu_pd(sum_arr, sum_vec);
            double sum = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];

            output_image[i * output_dim + j] = sum;
        }
    }
}

// Tiled prefetch convolution implementation
void tiled_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    int tile_size = TILE_SIZE;
    printf("using tile size %d\n", tile_size);
    int num_tiles = (output_dim + tile_size - 1) / tile_size;
    // printf("numtiles %d\n", num_tiles);
    int prefetch_distance = 8;
    for (int ti = 0; ti < num_tiles; ti++)
    {
        for (int tj = 0; tj < num_tiles; tj++)
        {
            int tile_start_i = ti * tile_size;
            int tile_start_j = tj * tile_size;
            int tile_end_i = min(tile_start_i + tile_size, output_dim);
            int tile_end_j = min(tile_start_j + tile_size, output_dim);

            for (int i = tile_start_i; i < tile_end_i; i++)
            {
                for (int j = tile_start_j; j < tile_end_j; j++)
                {
                    double sum = 0.0;
                    // printf("---------------------------------\n");
                    if (i + prefetch_distance < output_dim && j < output_dim)
                    {
                        _mm_prefetch((char *)&output_image[(i + prefetch_distance) * output_dim + j], _MM_HINT_T0);
                    }
                    for (int ki = 0; ki < kernel_size; ki++)
                    {
                        for (int kj = 0; kj < kernel_size; kj++)
                        {
                            int x = i + ki;
                            int y = j + kj;
                            // printf("adding %d to %d for x\n", ki, i);
                            // printf("adding %d to %d for y\n", kj, j);
                            // printf("will take input elemnt [%d][%d]\n", x, y);

                            if (x < dim && y < dim && x + prefetch_distance < dim)
                            {
                                _mm_prefetch((char *)&input_image[(x + prefetch_distance) * dim + y], _MM_HINT_T0);
                            }

                            if (ki + prefetch_distance < kernel_size && kj < kernel_size)
                            {
                                _mm_prefetch((char *)&kernel[(ki + prefetch_distance) * kernel_size + kj], _MM_HINT_T0);
                            }
                            sum += input_image[x * dim + y] * kernel[ki * kernel_size + kj];
                        }
                    }
                    // printf("at end calculated sum as %d", sum);
                    output_image[i * output_dim + j] = sum;
                }

                // for (int i = 0; i < output_dim; i++)
                // {
                //     for (int j = 0; j < output_dim; j++)
                //     {
                //         printf("%f ", output_image[i * output_dim + j]);
                //     }
                //     printf("\n");
                // }
            }
        }
    }
}

// SIMD tiled prefetch convolution implementation
void simd_tiled_prefetch_convolution(double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    int tile_size = TILE_SIZE;
    int num_tiles = (output_dim + tile_size - 1) / tile_size;
    // printf("NumTiles: %d\n", num_tiles);
    int prefetch_distance = 16;

    for (int ti = 0; ti < num_tiles; ti++)
    {
        for (int tj = 0; tj < num_tiles; tj++)
        {
            int tile_start_i = ti * tile_size;
            int tile_start_j = tj * tile_size;
            int tile_end_i = min(tile_start_i + tile_size, output_dim);
            int tile_end_j = min(tile_start_j + tile_size, output_dim);

            for (int i = tile_start_i; i < tile_end_i; i++)
            {
                for (int j = tile_start_j; j < tile_end_j; j++)
                {

                    __m256d sum_vec = _mm256_setzero_pd();

                    for (int ki = 0; ki < kernel_size; ki++)
                    {
                        for (int kj = 0; kj < kernel_size; kj += 4)
                        {
                            int x = i + ki;
                            int y = j + kj;

                            if (kj + prefetch_distance < kernel_size)
                            {
                                _mm_prefetch((char *)&input_image[x * dim + (y + prefetch_distance)], _MM_HINT_T0);
                                _mm_prefetch((char *)&kernel[ki * kernel_size + (kj + prefetch_distance)], _MM_HINT_T0);
                            }

                            if (kj == 0)
                            {
                                _mm_prefetch((char *)&output_image[i * output_dim + j], _MM_HINT_T0);
                            }
                            __m256d input_vec = _mm256_loadu_pd(&input_image[x * dim + y]);
                            __m256d kernel_vec = _mm256_loadu_pd(&kernel[ki * kernel_size + kj]);

                            __m256d mul_vec = _mm256_mul_pd(input_vec, kernel_vec);

                            sum_vec = _mm256_add_pd(sum_vec, mul_vec);
                        }
                    }

                    double sum_arr[4];
                    _mm256_storeu_pd(sum_arr, sum_vec);
                    double sum = sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];

                    output_image[i * output_dim + j] = sum;
                }
            }
        }
    }
}

static long perf_event_open(struct perf_event_attr *hw_event, pid_t pid, int cpu, int group_fd_for_cache_misses, unsigned long flags)
{
    return syscall(__NR_perf_event_open, hw_event, pid, cpu, group_fd_for_cache_misses, flags);
}
// Function to measure execution time of a convolution function
double measure_execution_time_and_MPKI(void (*func)(double *, double *, double *, int, int, int), double *input_image, double *output_image, double *kernel, int dim, int output_dim, int kernel_size)
{
    clock_t start, end;
    start = clock();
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

    func(input_image, output_image, kernel, dim, output_dim, kernel_size);

    ioctl(fd_for_cache_misses, PERF_EVENT_IOC_DISABLE, 0);
    read(fd_for_cache_misses, &cache_misses_count, sizeof(long long));

    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    read(fd, &count, sizeof(count));

    printf("Total instructions: %lld\n", count);
    printf("L1D cache misses: %lld\n", cache_misses_count);

    double MPKI = (double)cache_misses_count * 1000.0 / (double)count;
    printf("MPKI: %.2f\n", MPKI);

    close(fd_for_cache_misses);
    close(fd);

    end = clock();
    return (double)(end - start) / CLOCKS_PER_SEC;
}
