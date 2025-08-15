#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>
#include <chrono>
#include <device_launch_parameters.h>
#include <climits>
#include <algorithm>
#include <vector>
#include <cassert>

#define INF INT_MAX

// ==================== CUDA kernel ====================
__global__ void floydWarshallKernel(int* distanceMatrix, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && j < n) {
        int aik = distanceMatrix[i * n + k];
        int akj = distanceMatrix[k * n + j];

        int viaK = (aik == INF || akj == INF) ? INF : (aik + akj);
        if (distanceMatrix[i * n + j] > viaK) {
            distanceMatrix[i * n + j] = viaK;
        }
    }
}

static inline void cudaCheck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << msg << ": " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

void floydWarshallCUDA(int* h_distanceMatrix, int n) {
    int* d_distanceMatrix;
    size_t size = (size_t)n * n * sizeof(int);

    cudaCheck(cudaMalloc(&d_distanceMatrix, size), "cudaMalloc");
    cudaCheck(cudaMemcpy(d_distanceMatrix, h_distanceMatrix, size, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

    dim3 blockSize(16, 16);
    dim3 gridSize((n + blockSize.x - 1) / blockSize.x,
                  (n + blockSize.y - 1) / blockSize.y);

    for (int k = 0; k < n; k++) {
        floydWarshallKernel<<<gridSize, blockSize>>>(d_distanceMatrix, k, n);
        cudaCheck(cudaGetLastError(), "kernel launch");
        cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    cudaCheck(cudaMemcpy(h_distanceMatrix, d_distanceMatrix, size, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    cudaCheck(cudaFree(d_distanceMatrix), "cudaFree");
}

// ==================== CPU sekvencijalno ====================
void floydWarshallSequential(int* distanceMatrix, int n) {
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < n; i++) {
            int ik = distanceMatrix[i * n + k];
            if (ik == INF) continue;
            for (int j = 0; j < n; j++) {
                int kj = distanceMatrix[k * n + j];
                if (kj == INF) continue;
                int viaK = ik + kj;
                if (distanceMatrix[i * n + j] > viaK) {
                    distanceMatrix[i * n + j] = viaK;
                }
            }
        }
    }
}

// ==================== Ispis i pomoćno ====================
void printMatrix(const int* matrix, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (matrix[i * n + j] == INF) std::cout << "INF ";
            else std::cout << matrix[i * n + j] << " ";
        }
        std::cout << "\n";
    }
}

void generateRandomMatrix(int* matrix, int n, int maxWeight) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) {
                matrix[i * n + j] = 0;
            } else {
                matrix[i * n + j] = (rand() % maxWeight) + 1;
                if (rand() % 4 == 0) { // 25% sansa da nema veze
                    matrix[i * n + j] = INF;
                }
            }
        }
    }
}

// Potpuno gusta (bez INF)
void makeDense(int* m, int n, int maxWeight) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != j && m[i*n + j] == INF)
                m[i*n + j] = (rand() % maxWeight) + 1;
}

// INF ~10%
void reduceInfTo10Percent(int* m, int n, int maxWeight) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            if (m[i*n + j] == INF) {
                if ((rand() % 100) < 60) // ~60% zamijeni
                    m[i*n + j] = (rand() % maxWeight) + 1;
            }
        }
}

// Blok-struktura
void shapeBlockStructured(int* m, int n, int B,
                          int lowMax, int interMin, int interMax) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (i == j) { m[i*n + j] = 0; continue; }
            bool sameBlock = (i / B) == (j / B);
            int base = m[i*n + j];
            if (sameBlock) {
                m[i*n + j] = 1 + (base % lowMax);
            } else {
                int span = interMax - interMin + 1;
                m[i*n + j] = interMin + (base % span);
            }
        }
}

// Gustina != INF (bez dijagonale)
double density(const int* m, int n) {
    long long total = (long long)n * (n - 1);
    long long edges = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != j && m[i*n + j] != INF) edges++;
    return (double)edges / (double)total;
}

// Jednostavan checksum (za provjeru konzistentnosti umjesto potpunog ispisa)
long long checksum(const int* m, int n) {
    long long s = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            int v = m[i*n + j];
            // Izbjegni overflow u sumiranju INF-a:
            s += (v == INF) ? 7 : (v % 1000003);
        }
    return s;
}

bool assertEqual(const int* A, const int* B, int n) {
    for (int i = 0; i < n*n; ++i) {
        if (A[i] != B[i]) return false;
    }
    return true;
}

// Jedan “case runner”: pripremi matricu, pokreni CPU i CUDA, izmjeri, verifikuj
void runCase(const char* name, int* M, int n, bool printSmall, bool cudaOK) {
    std::vector<int> A(M, M + (size_t)n*n);
    std::vector<int> B = A;

    if (printSmall) {
        std::cout << "\n=== " << name << " (n=" << n << ") - inicijalna matrica ===\n";
        printMatrix(M, n);
    } else {
        std::cout << "\n=== " << name << " (n=" << n << ") ===\n";
        std::cout << "Pocetna gustina: " << density(M, n) * 100.0
                  << "%, checksum: " << checksum(M, n) << "\n";
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    floydWarshallSequential(A.data(), n);
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpuT = t1 - t0;

    std::cout << "Sekvencijalno: " << cpuT.count() << " s\n";

    if (!cudaOK) {
        std::cout << "CUDA nije dostupna — preskacem GPU run.\n";
        if (printSmall) {
            std::cout << "\nFW (Sequential):\n"; printMatrix(A.data(), n);
        } else {
            std::cout << "FW checksum CPU: " << checksum(A.data(), n) << "\n";
        }
        return;
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    floydWarshallCUDA(B.data(), n);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> gpuT = t3 - t2;

    bool ok = assertEqual(A.data(), B.data(), n);

    if (printSmall) {
        std::cout << "\nFW (Sequential):\n"; printMatrix(A.data(), n);
        std::cout << "\nFW (CUDA):\n";       printMatrix(B.data(), n);
        std::cout << "CUDA: " << gpuT.count() << " s\n";
        std::cout << "Jednak rezultat: " << (ok ? "DA" : "NE") << "\n";
    } else {
        std::cout << "CUDA:          " << gpuT.count() << " s\n";
        std::cout << "Speedup:       " << (cpuT.count() / gpuT.count()) << "x\n";
        std::cout << "FW checksum CPU: " << checksum(A.data(), n)
                  << " | GPU: " << checksum(B.data(), n)
                  << " | Equal: " << (ok ? "DA" : "NE") << "\n";
    }
}

static inline void printCudaVersions() {
    int rt = 0, dr = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&dr);
    std::cout << "CUDA runtime: " << rt << "  |  CUDA driver: " << dr << "\n";
    // Npr. 12040 ~ 12.4; 13000 ~ 13.0
}

static inline bool pickCudaDevice() {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(e) << "\n";
        return false;
    }
    if (count <= 0) {
        std::cerr << "No CUDA devices detected.\n";
        return false;
    }
    // Izaberi device 0 i ispiši osnovne info
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Using GPU 0: " << prop.name
              << " (SM " << prop.major << "." << prop.minor
              << ", " << (prop.totalGlobalMem / (1024*1024)) << " MB)\n";
    if (cudaSetDevice(0) != cudaSuccess) {
        std::cerr << "cudaSetDevice(0) failed.\n";
        return false;
    }
    return true;
}

int main() {
    printCudaVersions();
    bool cudaOK = pickCudaDevice();

    // Seed samo jednom
    std::srand((unsigned)std::time(nullptr));

    // ====== Mali primjeri (sekvencijalna često bolja) ======
    {
        int S1_n = 5;
        int S1[] = {
            0,   3,   INF, INF, 10,
            INF, 0,   1,   INF, INF,
            INF, INF, 0,   4,   INF,
            INF, INF, INF, 0,   2,
            INF, INF, INF, INF, 0
        };
        runCase("S1 - mali, rijedak", S1, S1_n, /*printSmall=*/true, cudaOK);
    }

    {
        int S2_n = 6;
        int S2[] = {
            0, 2, 5, INF, INF, INF,
            2, 0, 1, 3,   INF, INF,
            5, 1, 0, 2,   4,   INF,
            INF,3, 2, 0,  1,   5,
            INF,INF,4, 1, 0,   2,
            INF,INF,INF,5, 2,  0
        };
        runCase("S2 - uska traka", S2, S2_n, /*printSmall=*/true, cudaOK);
    }

    // ====== Veliki/gusti primjeri (paralela dobija) ======

    // P1 — gusta matrica
    {
        int n = 512;
        int maxW = 9;
        std::vector<int> P1(n * n);
        generateRandomMatrix(P1.data(), n, maxW);
        makeDense(P1.data(), n, maxW); // ukloni INF
        runCase("P1 - gusta (n=512)", P1.data(), n, /*printSmall=*/false, cudaOK);
    }

    // P2 — blok-struktura (idealno za tiled/GPU)
    {
        int n = 512, B = 32;
        int maxW = 20;
        std::vector<int> P2(n * n);
        generateRandomMatrix(P2.data(), n, maxW);
        makeDense(P2.data(), n, maxW);
        shapeBlockStructured(P2.data(), n, B, /*lowMax=*/5, /*interMin=*/6, /*interMax=*/12);
        runCase("P2 - blok-struktura (n=512, B=32)", P2.data(), n   , /*printSmall=*/false, cudaOK);
    }

    // P3 — skoro gust (~10% INF)
    {
        int n = 600;
        int maxW = 20;
        std::vector<int> P3(n * n);
        generateRandomMatrix(P3.data(), n, maxW); // 25% INF
        reduceInfTo10Percent(P3.data(), n, maxW); // ~10% INF
        runCase("P3 - skoro gust (~10% INF, n=600)", P3.data(), n   , /*printSmall=*/false, cudaOK);
    }

    return 0;
}
