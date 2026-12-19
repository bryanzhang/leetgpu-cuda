#include <array>
#include <cfloat>
#include <numeric>
#define main harness_entry
#include "harness.cu"
#undef main

// The FlashAttention wrapper is compiled as its own translation unit; its solve() is unmodified.
namespace fa_reference {
void prepare(const float*,const float*,const float*,int,int,int);
void forward();
void export_output(float*);
}
namespace v7 {
#define solve solve_v7
#include "../solutions/v7.cu"
#undef solve
}
namespace v81 {
#define solve solve_v81
#include "../solutions/v8_1xtf32.cu"
#undef solve
}
using Fn = decltype(&solve);
struct Runner { const char* name; Fn call; };
const Runner runners[] = {
    {"v7",v7::solve_v7},{"v8_1x",v81::solve_v81},
    {"fa_fp32_interface",solve},{"fa_native_fp16",nullptr}
};
constexpr int count_cases = sizeof(runners)/sizeof(runners[0]);
int main() {
    setvbuf(stdout,nullptr,_IOLBF,0);
    print_gpu();
    const Test t=random_test("perf",512,256,128,-0.1f,0.1f,789);
    const auto ref=reference(t);
    DeviceBuffers b(t);
    // FP16 preparation occurs outside native timing. Every timed FP32 solve repacks the same inputs.
    fa_reference::prepare(b.Q.p,b.K.p,b.V.p,b.M,b.N,b.d);
    auto launch=[&](int i) {
        if (auto fn=runners[i].call) fn(b.Q.p,b.K.p,b.V.p,b.out.p,b.M,b.N,b.d);
        else fa_reference::forward();
    };
    std::vector<float> fp16ref;
    for (int i=0;i<count_cases;i++) {
        b.poison_output();
        launch(i);
        if (!runners[i].call) fa_reference::export_output(b.out.p);
        check(cudaGetLastError(),"launch");
        check(cudaDeviceSynchronize(),"validate");
        auto got=b.out.read();
        const auto result=compare(got,ref);
        double err=0.0;
        for(size_t j=0;j<got.size();j++) err=std::max(err,std::abs(double(got[j])-ref[j]));
        printf("CHECK %s mismatches=%zu max_abs_err=%.10g\n",runners[i].name,result.mismatches,err);
        if(result.mismatches) return 2;
        if(runners[i].call==solve) fp16ref=got;
        if(!runners[i].call && got!=fp16ref) return 3;
    }
    constexpr int rounds=7,runs=96;
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start),"event");
    check(cudaEventCreate(&stop),"event");
    for(int r=0;r<30;r++) for(int i=0;i<count_cases;i++) for(int j=0;j<300;j++) launch(i);
    check(cudaDeviceSynchronize(),"warmup");
    std::mt19937 gen(124);
    std::vector<float> medians[count_cases];
    for(int r=0;r<rounds;r++) {
        // 24 balanced orders, each runner appears six times in each position.
        std::vector<std::array<int,count_cases>> orders;
        for (int k = 0; k < 24 / count_cases; ++k) {
            std::array<int,count_cases> o;
            std::iota(o.begin(), o.end(), 0);
            std::shuffle(o.begin(),o.end(),gen);
            for(int i=0;i<count_cases;i++){
                orders.push_back(o);
                std::rotate(o.begin(),o.begin()+1,o.end());
            }
        }
        std::shuffle(orders.begin(),orders.end(),gen);
        std::vector<float> times[count_cases];
        int group=0;
        for(const auto& order:orders) {
            ++group;
            for (auto i:order) {
                for(int j=0;j<6;j++) launch(i);
                check(cudaEventRecord(start),"start");
                for(int j=0;j<runs;j++) launch(i);
                check(cudaEventRecord(stop),"stop");
                check(cudaEventSynchronize(stop),"sync");
                check(cudaGetLastError(),"timing");
                float ms;
                check(cudaEventElapsedTime(&ms,start,stop),"elapsed");
                times[i].push_back(ms*1000/runs);
                printf("SAMPLE %d %d %s %.6f\n",r+1,group,runners[i].name,times[i].back());
            }
        }
        for(int i=0;i<count_cases;i++){
            const auto s=stats(times[i]);
            medians[i].push_back(s.median);
            printf("ROUND %d %s %.6f %.6f %.6f %.6f\n",r+1,runners[i].name,s.median,s.min,s.mean,s.max);
        }
    }
    puts("Columns: variant median_us min_us mean_us max_us (over round medians)");
    for(int i=0;i<count_cases;i++){
        const auto s=stats(medians[i]);
        printf("RESULT %s %.6f %.6f %.6f %.6f\n",runners[i].name,s.median,s.min,s.mean,s.max);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
