// One scratch mjData per thread. Never reorder a target's candidate list.
#include "scan_kernel.cc"
#include <omp.h>
extern "C" void batch_endpoints(const mjModel* model, mjData** scratch, int threads,
    const int* ids, int ground, int wrist, int base, const double* tip,
    const double* rotations, const double* xyz, const double* joints,
    const int* starts, int count, int* status, int* pairs) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic,4)
    for(int i=0;i<count;i++) {
        int start=starts[i], n=starts[i+1]-start;
        if (!n) continue;
        scan_endpoints(model, scratch[omp_get_thread_num()], ids, ground, wrist, base,
                       tip, rotations+9*i, xyz+3*i, joints+7*start, 0, n,
                       status+start, pairs+2*start);
    }
}

// Match Bank.seeds: KD rank, unique Sobol sample, then both shoulder branches.
extern "C" void gather(const long long* near, int n, int k, const long long* groups,
                       const long long* mate, const double* bank, float* out) {
    for (int i=0; i<n; ++i) {
        long long used[32];
        int count=0;
        float* dst=out+64*7*i;
        for (int j=0; j<k && count<32; ++j) {
            auto p=near[k*i+j], group=groups[p];
            if (std::find(used,used+count,group)!=used+count) continue;
            used[count++]=group;
            dst=std::copy_n(bank+p*7,7,dst);
            if (mate[p]>=0) dst=std::copy_n(bank+mate[p]*7,7,dst);
        }
    }
}
