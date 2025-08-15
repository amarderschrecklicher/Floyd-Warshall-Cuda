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
#include <functional>
#define INF INT_MAX
using CudaFW = std::function<void(int*, int)>;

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

// pristup sa shared memorijom
__global__ void floydWarshallKernel2(int* __restrict__ D, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ int s[];
    int* rowK = s;                     // dužine blockDim.y
    int* colK = s + blockDim.y;        // dužine blockDim.x

    // Učitati D[i,k] jednom po vrsti u bloku
    if (threadIdx.x == 0 && i < n) rowK[threadIdx.y] = D[i * n + k];
    // Učitati D[k,j] jednom po koloni u bloku
    if (threadIdx.y == 0 && j < n) colK[threadIdx.x] = D[k * n + j];
    __syncthreads();

    if (i < n && j < n) {
        int aik = rowK[threadIdx.y];
        int akj = colK[threadIdx.x];
        int dij = D[i * n + j];

        // Paziti na "INF" i overflow sabiranja
        int viaK;
        if (aik == INF || akj == INF) {
            viaK = INF;
        } else {
            // ako koristiš INT, izbjegni overflow
            long long sum = (long long)aik + (long long)akj;
            viaK = (sum > INT_MAX) ? INT_MAX : (int)sum;
        }

        if (dij > viaK) D[i * n + j] = viaK;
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

    // blockSize(16, 16);
    dim3 blockSize(16,16);
    
    dim3 gridSize((n + blockSize.x - 1) / blockSize.x,
                  (n + blockSize.y - 1) / blockSize.y);

    for (int k = 0; k < n; k++) {
        floydWarshallKernel<<<gridSize, blockSize>>>(d_distanceMatrix, k, n);
        cudaCheck(cudaGetLastError(), "kernel launch");
        
    }
    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    cudaCheck(cudaMemcpy(h_distanceMatrix, d_distanceMatrix, size, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    cudaCheck(cudaFree(d_distanceMatrix), "cudaFree");
}

// ======= TILED / SHARED-MEM FLOYD–WARSHALL =======
#ifndef TILE
#define TILE 32   // probaj 32 ili 16; 32 često radi bolje na Ada (RTX 40xx)
#endif

__device__ __forceinline__ int minPlus(int a, int b, int c) {
    // vrati min(c, a+b) uz INF guard
    if (a == INF || b == INF) return c;
    int s = a + b;
    return (s < c) ? s : c;
}

// --- FAZA 1: Diagonalni blok (kblk,kblk) ---
__global__ void fw_phase1(int* D, int n, int kblk) {
    __shared__ int s[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i  = kblk * TILE + ty;
    int j  = kblk * TILE + tx;

    // učitaj tile u shared
    s[ty][tx] = (i<n && j<n) ? D[i*n + j] : INF;
    __syncthreads();

    // FW unutar dijagonalnog tile-a: svi koriste shared
    for (int kk = 0; kk < TILE; ++kk) {
        int via = (s[ty][kk] == INF || s[kk][tx] == INF) ? INF : (s[ty][kk] + s[kk][tx]);
        if (via < s[ty][tx]) s[ty][tx] = via;
        __syncthreads();
    }

    // upiši nazad
    if (i<n && j<n) D[i*n + j] = s[ty][tx];
}

// --- FAZA 2a: Red blokovi (kblk, jb), jb != kblk ---
// update: R = min(R, R * Dk)  gdje je Dk dijagonalni tile
__global__ void fw_phase2_row(int* D, int n, int kblk) {
    int jb = blockIdx.x;
    if (jb == kblk) return;

    __shared__ int sRow[TILE][TILE];
    __shared__ int sDiag[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int i  = kblk * TILE + ty;     // isti red kao dijagonalni blok
    int j  = jb   * TILE + tx;

    // učitaj row tile i dijagonalni tile
    sRow[ty][tx]  = (i<n && j<n) ? D[i*n + j] : INF;

    int dj = kblk * TILE + tx;
    int di = kblk * TILE + ty;
    sDiag[ty][tx] = (di<n && dj<n) ? D[di*n + dj] : INF;

    __syncthreads();

    // R = min(R, R[:,kk] + Dk[kk,:])
    for (int kk = 0; kk < TILE; ++kk) {
        int via = (sRow[ty][kk] == INF || sDiag[kk][tx] == INF) ? INF : (sRow[ty][kk] + sDiag[kk][tx]);
        if (via < sRow[ty][tx]) sRow[ty][tx] = via;
        __syncthreads();
    }

    if (i<n && j<n) D[i*n + j] = sRow[ty][tx];
}

// --- FAZA 2b: Kolona blokovi (ib, kblk), ib != kblk ---
// update: C = min(C, Dk * C)  gdje je Dk dijagonalni tile
__global__ void fw_phase2_col(int* D, int n, int kblk) {
    int ib = blockIdx.y;
    if (ib == kblk) return;

    __shared__ int sCol[TILE][TILE];
    __shared__ int sDiag[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int i  = ib   * TILE + ty;
    int j  = kblk * TILE + tx;     // ista kolona kao dijagonalni blok

    sCol[ty][tx]  = (i<n && j<n) ? D[i*n + j] : INF;

    int dj = kblk * TILE + tx;
    int di = kblk * TILE + ty;
    sDiag[ty][tx] = (di<n && dj<n) ? D[di*n + dj] : INF;

    __syncthreads();

    // C = min(C, Dk[:,kk] + C[kk,:])
    for (int kk = 0; kk < TILE; ++kk) {
        int via = (sDiag[ty][kk] == INF || sCol[kk][tx] == INF) ? INF : (sDiag[ty][kk] + sCol[kk][tx]);
        if (via < sCol[ty][tx]) sCol[ty][tx] = via;
        __syncthreads();
    }

    if (i<n && j<n) D[i*n + j] = sCol[ty][tx];
}

// --- FAZA 3: Svi ostali blokovi (ib != kblk, jb != kblk) ---
// update: M = min(M, R * C) gdje su R = (ib, kblk) kolona-blok, C = (kblk, jb) red-blok
__global__ void fw_phase3(int* D, int n, int kblk) {
    int ib = blockIdx.y;
    int jb = blockIdx.x;
    if (ib == kblk || jb == kblk) return;

    __shared__ int sA[TILE][TILE]; // (ib, kblk)
    __shared__ int sB[TILE][TILE]; // (kblk, jb)
    __shared__ int sC[TILE][TILE]; // (ib, jb)   (ciljni tile)

    int tx = threadIdx.x, ty = threadIdx.y;

    int iA = ib   * TILE + ty;
    int jA = kblk * TILE + tx;

    int iB = kblk * TILE + ty;
    int jB = jb   * TILE + tx;

    int iC = ib   * TILE + ty;
    int jC = jb   * TILE + tx;

    sA[ty][tx] = (iA<n && jA<n) ? D[iA*n + jA] : INF;
    sB[ty][tx] = (iB<n && jB<n) ? D[iB*n + jB] : INF;
    sC[ty][tx] = (iC<n && jC<n) ? D[iC*n + jC] : INF;
    __syncthreads();

    // sC = min(sC, sA * sB) (min-plus množenje u bloku)
    for (int kk = 0; kk < TILE; ++kk) {
        int via = (sA[ty][kk] == INF || sB[kk][tx] == INF) ? INF : (sA[ty][kk] + sB[kk][tx]);
        if (via < sC[ty][tx]) sC[ty][tx] = via;
        __syncthreads();
    }

    if (iC<n && jC<n) D[iC*n + jC] = sC[ty][tx];
}

// --- Host driver za tiled varijantu ---
void floydWarshallCUDA_Tiled(int* h_distanceMatrix, int n) {
    int *dD = nullptr;
    size_t bytes = (size_t)n * n * sizeof(int);
    cudaError_t e;

    e = cudaMalloc(&dD, bytes);
    if (e != cudaSuccess) {
        std::cerr << "cudaMalloc failed: " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
    e = cudaMemcpy(dD, h_distanceMatrix, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        std::cerr << "H2D memcpy failed: " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }

    dim3 threads(TILE, TILE);               // 32x32 ili 16x16
    int nBlocks = (n + TILE - 1) / TILE;    // broj blokova po dimenziji

    for (int kblk = 0; kblk < nBlocks; ++kblk) {
        // Faza 1: dijagonalni blok
        fw_phase1<<<dim3(1,1), threads>>>(dD, n, kblk);
        cudaDeviceSynchronize();

        // Faza 2: red i kolona oko dijagonale
        // red: (kblk, jb), jb in [0..nBlocks), jb!=kblk
        fw_phase2_row<<<dim3(nBlocks,1), threads>>>(dD, n, kblk);
        cudaDeviceSynchronize();

        // kolona: (ib, kblk), ib in [0..nBlocks), ib!=kblk
        fw_phase2_col<<<dim3(1,nBlocks), threads>>>(dD, n, kblk);
        cudaDeviceSynchronize();

        // Faza 3: svi ostali blokovi
        fw_phase3<<<dim3(nBlocks, nBlocks), threads>>>(dD, n, kblk);
        cudaDeviceSynchronize();
    }

    e = cudaMemcpy(h_distanceMatrix, dD, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        std::cerr << "D2H memcpy failed: " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
    cudaFree(dD);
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
void runCase(const char* name, int* M, int n, bool printSmall, bool cudaOK,CudaFW gpuFW) {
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
    gpuFW(B.data(), n);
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


    // P1 — gusta matrica
    {
        int n = 4096;
        int maxW = 9;
        std::vector<int> P1(n * n);
        generateRandomMatrix(P1.data(), n, maxW);
        makeDense(P1.data(), n, maxW); // ukloni INF
        runCase("P1 - gusta (n=4096) batch(16, 16)", P1.data(), n, /*printSmall=*/false, cudaOK,CudaFW(floydWarshallCUDA));
        //runCase("P1 - gusta (n=2100) TILED", P1.data(), n, /*printSmall=*/false, cudaOK,CudaFW(floydWarshallCUDA_Tiled));
    }



    return 0;
}
