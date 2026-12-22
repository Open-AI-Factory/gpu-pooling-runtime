#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do{ cudaError_t _rc_=(x); if(_rc_!=cudaSuccess){ \
  printf("ERR %d: %s\n", __LINE__, cudaGetErrorString(_rc_)); return -1.0; } }while(0)

static double bench(int src, int dst, size_t bytes, int iters) {
    void *bufSrc=nullptr,*bufDst=nullptr;
    cudaEvent_t evStart, evEnd;
    CK(cudaSetDevice(src)); CK(cudaMalloc(&bufSrc, bytes));
    CK(cudaSetDevice(dst)); CK(cudaMalloc(&bufDst, bytes));
    CK(cudaSetDevice(src));
    CK(cudaEventCreate(&evStart)); CK(cudaEventCreate(&evEnd));
    for (int i=0;i<5;i++) CK(cudaMemcpyPeer(bufDst,dst,bufSrc,src,bytes));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(evStart));
    for (int i=0;i<iters;i++) CK(cudaMemcpyPeer(bufDst,dst,bufSrc,src,bytes));
    CK(cudaEventRecord(evEnd)); CK(cudaEventSynchronize(evEnd));
    float ms=0; CK(cudaEventElapsedTime(&ms,evStart,evEnd));
    cudaFree(bufSrc); cudaSetDevice(dst); cudaFree(bufDst);
    cudaEventDestroy(evStart); cudaEventDestroy(evEnd);
    return (double)bytes*iters/(ms/1000.0)/1e9;
}

int main(){
    int n=0; cudaGetDeviceCount(&n);
    printf("GPU 개수: %d\n", n);
    if (n < 2) { printf("2장 필요. 측정 불가\n"); return 1; }

    for (int i=0;i<n;i++){ cudaDeviceProp p; cudaGetDeviceProperties(&p,i);
        printf("  GPU%d %s\n", i, p.name); }

    int canPeer=0; cudaDeviceCanAccessPeer(&canPeer,0,1);
    printf("\nP2P 가능 여부(0<->1): %d\n", canPeer);

    const size_t BYTES = 256ull*1024*1024;
    const int ITERS = 20;

    printf("\n--- peer access 비활성 (호스트 경유) ---\n");
    double off01 = bench(0,1,BYTES,ITERS);
    double off10 = bench(1,0,BYTES,ITERS);
    printf("  GPU0 -> GPU1 : %.2f GB/s\n  GPU1 -> GPU0 : %.2f GB/s\n", off01, off10);

    if (canPeer) {
        cudaSetDevice(0); cudaDeviceEnablePeerAccess(1,0);
        cudaSetDevice(1); cudaDeviceEnablePeerAccess(0,0);
        printf("\n--- peer access 활성 (NVLink) ---\n");
        double on01 = bench(0,1,BYTES,ITERS);
        double on10 = bench(1,0,BYTES,ITERS);
        printf("  GPU0 -> GPU1 : %.2f GB/s\n  GPU1 -> GPU0 : %.2f GB/s\n", on01, on10);
        printf("\n=== 비율 (NVLink / 호스트경유) ===\n");
        printf("  0->1 : %.2fx\n  1->0 : %.2fx\n", on01/off01, on10/off10);
        printf("\nLINK_COST 보정 입력값:\n");
        printf("  NV  = %.2f GB/s\n  SYS = %.2f GB/s\n", (on01+on10)/2, (off01+off10)/2);
    }
    return 0;
}
