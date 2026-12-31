// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone diagnostic. All three GPU paths consume the same physical inputs.
// No service client, installed driver change or application integration.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#define ELDEN_MATRIX_AUDIT 1
#include "AdrenoCompute.h"
#include "MatrixFrame.h"
#include <cassert>

using namespace elden::gpu;
using elden::native::Tile;
static Half *data(Buffer x) { return static_cast<Half *>(x.contents); }

struct ProductTest {
    Device &gpu;
    ProductTest(Device &device,unsigned size):gpu(device),n(size) {}
    unsigned n;
    size_t count=size_t(n)*n;
    Buffer buffer() {
        auto b=[gpu.metal newBufferWithLength:count*sizeof(Half) options:MTLResourceStorageModeShared];
        assert(b);
        return b;
    }
    Buffer a=buffer(),b=buffer(),original=buffer(),wide=buffer(),small=buffer();
    MPSMatrixMultiplication *op=[[MPSMatrixMultiplication alloc] initWithDevice:gpu.metal
        transposeLeft:NO transposeRight:NO resultRows:n resultColumns:n interiorColumns:n alpha:1 beta:0];

    void run(Tile tile,Buffer x,Buffer out) {
        memset(out.contents,0xff,count*2);
        Batch batch(gpu,0);
        if (tile==Tile::Automatic) {
            auto desc=[MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:2*n dataType:MPSDataTypeFloat16];
            auto matrix=[&](Buffer v){return [[MPSMatrix alloc] initWithBuffer:v descriptor:desc];};
            assert(op);
            [op encodeToCommandBuffer:batch.cmd leftMatrix:matrix(x) rightMatrix:matrix(b) resultMatrix:matrix(out)];
        } else {
            assert(batch.product(true,{n,n,n,0},x,b,out,1,nil,tile));
        }
        assert(batch.finish());
    }
    // Full K, ungrouped. Half products fit in float. Compare one rounding at
    // storage with rounding each eight-term dot before adding it to the sum.
    std::vector<double> reference(const Half *x,Half *serial=nullptr,Half *blocks=nullptr) {
        std::vector<double> exact(count);
        const Half *weights=data(b);
        std::vector<float> sum(n),partial(n),acc(n);
        for (unsigned r=0;r<n;r++) {
            auto row=exact.data()+r*n;
            std::fill(sum.begin(),sum.end(),0);
            std::fill(acc.begin(),acc.end(),0);
            for (unsigned k=0;k<n;k++) {
                float left=x[r*n+k];
                for (unsigned j=0;j<n;j++) {
                    float term=left*float(weights[k*n+j]);
                    row[j]+=double(term);
                    if (serial) sum[j]+=term;
                }
                if (!blocks) continue;
                // Row XOR follows the 8x8 lane exchange in compiler/matrix.cpp.
                unsigned q=k^(r&7);
                for (unsigned j=0;j<n;j++) partial[j]+=float(x[r*n+q])*float(weights[q*n+j]);
                if (k%8==7) for (unsigned j=0;j<n;j++) {
                    acc[j]+=float(Half(partial[j]));
                    partial[j]=0;
                }
            }
            for (unsigned j=0;j<n;j++) {
                if (serial) serial[r*n+j]=Half(sum[j]);
                if (blocks) blocks[r*n+j]=Half(acc[j]);
            }
        }
        return exact;
    }
    template<class T> unsigned different(const Half *x,const T *y) {
        unsigned diff=0;
        for (size_t i=0;i<count;i++) diff+=x[i]!=Half(y[i]);
        return diff;
    }
    // Include exact half ties and values just to either side, for both
    // signs. The small term disappears in ordinary float accumulation.
    void boundaries() {
        constexpr unsigned k=13,m=9,cols=7,pitch=16;
        auto left=data(a),right=data(b);
        std::fill_n(left,m*pitch,Half(NAN));
        std::fill_n(right,cols*pitch,Half(NAN));
        for (unsigned j=0;j<cols;j++) {
            std::fill_n(right+j*pitch,k,Half(1));
            right[j*pitch+2]=Half(0x1p-14f);
        }
        for (unsigned i=0;i<m;i++) {
            auto row=left+i*pitch;
            std::fill_n(row,k,Half(0));
            float sign=i<3 ? 1 : -1;
            row[0]=Half(sign);
            row[1]=Half(sign*0x1p-11f);
            row[2]=Half(sign*(int(i%3)-1)*0x1p-14f);
            if (i>=6) row[0]=Half(i==6 ? NAN : i==7 ? INFINITY : -INFINITY);
        }
        std::fill_n(data(wide),count,Half(123));
        Batch batch(gpu,0);
        assert(batch.product(true,{m,cols,k,1,0,0,0,pitch},a,b,wide));
        assert(batch.finish());
        for (unsigned i=0;i<m;i++) for (unsigned j=0;j<cols;j++) {
            double ref=0;
            for (unsigned t=0;t<k;t++) ref+=double(left[i*pitch+t])*right[j*pitch+t];
            float got=data(wide)[i*cols+j];
            assert(std::isnan(ref) ? std::isnan(got) : got==float(Half(ref)));
        }
        for (size_t i=m*cols;i<count;i++) assert(data(wide)[i]==123);
        assert(!elden::native::agrees(wide.contents,wide.contents,2,m*cols));
        puts("PASS NT pitch=16 tail=9x7x13 ties=6 nonfinite=3 guard=ok");
    }
    bool candidates=true;
    bool audit(Frame f) {
        f.fill(data(a),true);
        f.fill(data(b),false);
        run(Tile::Automatic,a,original);
        run(Tile::Block64,a,wide);
        run(Tile::Block32,a,small);
        std::vector<Half> serial(count),blocks(count);
        auto exact=reference(data(a),serial.data(),blocks.data());
        bool pass=true;
        auto compare=[&](const char *label,const Half *values) {
            printf("%s f=%u path=%s vs_fp64=%u vs_fp32=%u vs_dot8=%u vs_mps=%u\n",
                   f.real?"real":f.dense?"dense":"exact",f.f,label,different(values,exact.data()),
                   different(values,serial.data()),different(values,blocks.data()),different(values,data(original)));
            bool ok=f.real ? f.checkReal(label,values,n,1,0,exact.data())
                           : f.check(label,values,n,1,Clock::now());
            if (values!=data(original)) candidates &= ok;
            pass &= ok;
        };
        compare("mps",data(original));
        compare("tile64",data(wide));
        compare("tile32",data(small));
        printf("local_agrees=%u tiles_differ=%u\n",elden::native::agrees(original.contents,wide.contents,2,count),
               different(data(wide),data(small)));
        return pass;
    }

    // Every path owns its next state. Never feed a reference back into
    // a candidate. Round the FP64 reference at the same storage boundary.
    void recurrent() {
        std::vector<Half> ref(count),next(count);
        Buffer replay=buffer();
        for (size_t i=0;i<count;i++) ref[i]=Half(sample(i/n,i%n,39)/64.f);
        for (auto state:{original,replay,wide,small}) memcpy(state.contents,ref.data(),count*2);
        for (unsigned step=1;step<=15;step++) @autoreleasepool {
            for (size_t i=0;i<count;i++) data(b)[i]=Half(sample(i/n,i%n,41+step)/420.f);
            auto expected=reference(ref.data());
            for (size_t i=0;i<count;i++) next[i]=Half(expected[i]);
            auto advance=[&](Buffer state,Tile tile) {
                memcpy(a.contents,state.contents,count*2);
                run(tile,a,state);
            };
            advance(original,Tile::Automatic);
            advance(replay,Tile::Automatic);
            advance(wide,Tile::Block64);
            advance(small,Tile::Block32);
            assert(!memcmp(original.contents,replay.contents,count*2));
            auto error=[&](const Half *x,const Half *y) {
                double norm=0,square=0;
                for (size_t i=0;i<count;i++) {
                    const double v=x[i],d=v-y[i];
                    norm+=v*v; square+=d*d;
                }
                assert(norm>0 && std::isfinite(square));
                return std::sqrt(square/norm);
            };
            printf("step=%u replay_diff=0 mps_ref=%.9g wide_ref=%.9g small_ref=%.9g wide_mps=%.9g tiles_diff=%u\n",
                   step,error(next.data(),data(original)),error(next.data(),data(wide)),error(next.data(),data(small)),
                   error(data(original),data(wide)),different(data(wide),data(small)));
            assert(!memcmp(wide.contents,small.contents,count*2));
            ref.swap(next);
        }
    }
};

int main(int argc,char **argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        Device gpu;
        if (!gpu.queue || ![gpu.metal supportsFamily:MTLGPUFamilyApple7] || !MPSSupportsMTLDevice(gpu.metal)) return 2;
        ProductTest sequence{gpu,128};
        sequence.boundaries();
        if (argc==2 && !strcmp(argv[1],"--steps")) {
            sequence.recurrent();
            return 0;
        }
        if (argc!=1) return 64;
        ProductTest test{gpu,1024};
        bool pass=test.audit({1024,1024,0,false,false,false,1});
        pass &= test.audit({1024,1024,0,false,true,false,1});
        for (unsigned f:{0,1,2,4}) @autoreleasepool {
            pass &= test.audit({1024,1024,f,false,false,true,1});
        }
        sequence.recurrent();
        printf("AUDIT candidates=%u all=%u\n",unsigned(test.candidates),unsigned(pass));
        if (!test.candidates) return 17;
        return pass ? 0 : 16;
    }
}
