// Restore of one cached prefix from disk to GPU memory, as a standalone benchmark (not wired into LMCache).
//
// The prefix is stored as fixed-size chunk files (256 tokens of KV each, as LMCache does).
//   serial    : read every chunk into pinned memory, then copy the whole prefix to the GPU
//   pipelined : T reader threads; each reads a chunk with O_DIRECT and starts its DMA while the others keep reading
//
//   restore <dir> [--tokens 8192] [--chunk-tokens 256] [--bytes-per-token 28672] [--threads 1,2,4,8] [--reps 5]
//
// Prints CSV: mode,threads,rep,bytes,seconds,gb_per_s. Exits non-zero if the bytes on the GPU differ from the files.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CUDA(x)                                                                                \
    do {                                                                                       \
        cudaError_t e = (x);                                                                   \
        if (e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA %s at line %d\n", cudaGetErrorString(e), __LINE__);     \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static const size_t ALIGN = 4096;  // O_DIRECT needs block-aligned buffers, sizes and offsets

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string chunk_path(const std::string& dir, int i) { return dir + "/chunk" + std::to_string(i); }

// Pattern that differs between chunks and between positions, so a misplaced chunk is detected.
static unsigned char pattern(int chunk, size_t off) { return static_cast<unsigned char>(chunk * 131 + off / 7); }

static void write_chunks(const std::string& dir, int n, size_t bytes, char* buf) {
    for (int i = 0; i < n; ++i) {
        for (size_t o = 0; o < bytes; ++o) buf[o] = static_cast<char>(pattern(i, o));
        int fd = open(chunk_path(dir, i).c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || write(fd, buf, bytes) != static_cast<ssize_t>(bytes) || fsync(fd) != 0) {
            std::perror("write chunk");
            std::exit(1);
        }
        close(fd);
    }
}

static void read_chunk(const std::string& dir, int i, size_t bytes, char* buf) {
    int fd = open(chunk_path(dir, i).c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0 || pread(fd, buf, bytes, 0) != static_cast<ssize_t>(bytes)) {
        std::perror("read chunk");
        std::exit(1);
    }
    close(fd);
}

static double serial(const std::string& dir, int n, size_t bytes, char* host, void* gpu) {
    double t0 = now();
    for (int i = 0; i < n; ++i) read_chunk(dir, i, bytes, host + i * bytes);
    CUDA(cudaMemcpy(gpu, host, n * bytes, cudaMemcpyHostToDevice));
    CUDA(cudaDeviceSynchronize());
    return now() - t0;
}

static double pipelined(const std::string& dir, int n, size_t bytes, char* host, void* gpu, int threads) {
    std::vector<cudaStream_t> streams(threads);
    for (auto& s : streams) CUDA(cudaStreamCreate(&s));
    std::atomic<int> next{0};
    double t0 = now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for (int i = next++; i < n; i = next++) {
                read_chunk(dir, i, bytes, host + i * bytes);
                CUDA(cudaMemcpyAsync(static_cast<char*>(gpu) + i * bytes, host + i * bytes, bytes,
                                     cudaMemcpyHostToDevice, streams[t]));
            }
        });
    for (auto& th : pool) th.join();
    for (auto& s : streams) CUDA(cudaStreamSynchronize(s));
    double dt = now() - t0;
    for (auto& s : streams) CUDA(cudaStreamDestroy(s));
    return dt;
}

static bool verify(int n, size_t bytes, const void* gpu) {
    std::vector<char> back(n * bytes);
    CUDA(cudaMemcpy(back.data(), gpu, back.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        for (size_t o = 0; o < bytes; ++o)
            if (static_cast<unsigned char>(back[i * bytes + o]) != pattern(i, o)) return false;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: restore <dir> [options]\n");
        return 2;
    }
    std::string dir = argv[1], thread_list = "1,2,4,8";
    long tokens = 8192, chunk_tokens = 256, bytes_per_token = 28672, reps = 5;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--tokens") tokens = std::atol(argv[i + 1]);
        else if (k == "--chunk-tokens") chunk_tokens = std::atol(argv[i + 1]);
        else if (k == "--bytes-per-token") bytes_per_token = std::atol(argv[i + 1]);
        else if (k == "--threads") thread_list = argv[i + 1];
        else if (k == "--reps") reps = std::atol(argv[i + 1]);
    }
    size_t bytes = chunk_tokens * bytes_per_token / ALIGN * ALIGN;
    int n = static_cast<int>(tokens / chunk_tokens);

    char* host = nullptr;
    void* gpu = nullptr;
    CUDA(cudaHostAlloc(reinterpret_cast<void**>(&host), n * bytes, cudaHostAllocDefault));  // page-locked, page-aligned
    CUDA(cudaMalloc(&gpu, n * bytes));
    write_chunks(dir, n, bytes, host);

    std::printf("mode,threads,rep,bytes,seconds,gb_per_s\n");
    auto report = [&](const char* mode, int threads, int rep, double s) {
        std::printf("%s,%d,%d,%zu,%.6f,%.3f\n", mode, threads, rep, n * bytes, s, n * bytes / s / 1e9);
        if (!verify(n, bytes, gpu)) {
            std::fprintf(stderr, "data mismatch (%s, %d threads)\n", mode, threads);
            std::exit(1);
        }
        CUDA(cudaMemset(gpu, 0, n * bytes));
    };
    for (int r = 0; r < reps; ++r) {
        report("serial", 1, r, serial(dir, n, bytes, host, gpu));
        for (size_t p = 0; p < thread_list.size();) {
            size_t q = thread_list.find(',', p);
            if (q == std::string::npos) q = thread_list.size();
            int t = std::atoi(thread_list.substr(p, q - p).c_str());
            report("pipelined", t, r, pipelined(dir, n, bytes, host, gpu, t));
            p = q + 1;
        }
    }
    for (int i = 0; i < n; ++i) unlink(chunk_path(dir, i).c_str());
    return 0;
}
