// SPDX-License-Identifier: BSD-2-Clause-Patent
// Execute the production Metal kernels. References use direct scalar math,
// including spatial cross-correlation with no Winograd transform.
#include "AdrenoCompute.h"
#include <cassert>
#include <cmath>
#include <random>
#include <vector>

using namespace elden::gpu;
template<class T> struct Check {
    Device &device;
    static constexpr bool half=sizeof(T)==2;
    std::mt19937 rng{720};
    unsigned cases=0;
    double peak=0;
    Buffer input(size_t n) {
        Buffer v=[device.metal newBufferWithLength:n*sizeof(T) options:MTLResourceStorageModeShared];
        assert(v);
        std::uniform_real_distribution<float> dist(-.4f,.4f);
        for (size_t i=0;i<n;i++) ((T *)v.contents)[i]=T(dist(rng));
        return v;
    }
    static double at(Buffer x,size_t i) {return ((const T *)x.contents)[i];}
    template<class F> void compare(Batch &cmd,Buffer y,unsigned n,F ref) {
        assert(cmd.finish());
        for (unsigned i=0;i<n;i++) {
            double v=ref(i),diff=std::abs(at(y,i)-v);
            peak=std::max(peak,diff);
            assert(std::isfinite(diff) && diff<=(half ? .0006 : .00001)*(1+std::abs(v)));
        }
        assert(at(y,n)==T(123));
        cases++;
    }
    Buffer output(unsigned n) {
        auto y=input(n+1);
        ((T *)y.contents)[n]=123;
        return y;
    }
    void gemm(unsigned m,unsigned n,unsigned k,bool t,unsigned batches=1) {
        Batch cmd(device,0);
        auto x=input(m*k*batches),w=input(n*k*batches),y=output(m*n*batches);
        Shape s{m,n,k,t};
        assert(!cmd.product(half,s,x,w,x));
        assert(!cmd.product(half,s,x,w,input(m*n-1)));
        assert(cmd.product(half,s,x,w,y,batches));
        compare(cmd,y,m*n*batches,[&](unsigned i) {
            double sum=0;
            for (unsigned j=0;j<k;j++) sum+=at(x,(i/n)*k+j)*at(w,(i/(m*n))*n*k+(t ? (i%n)*k+j : j*n+i%n));
            return sum;
        });
    }
    void rows(unsigned k,unsigned n,bool soft,bool affine=true) {
        Batch cmd(device,1<<20);
        constexpr unsigned m=3;
        auto x=input(m*n*k),g=input(k),b=input(k),y=output(m*n*k);
        Shape p{m,n,k,soft || !affine ? 0u : 3u,1.e-5f};
        if (soft) for (unsigned i=0;i<m*n*k;i++) ((T *)x.contents)[i]+=T(100);
        assert(!cmd.reduce(half,soft,p,x,g,b,x));
        assert(cmd.reduce(half,soft,p,x,g,b,y));
        std::vector<double> means(m*n),sums(m*n);
        for (unsigned i=0;i<m*n*k;i++) {
            size_t id=(i/(n*k))*n+i%n;
            means[id]+=at(x,i)/k;
        }
        for (unsigned i=0;i<m*n*k;i++) {
            size_t id=(i/(n*k))*n+i%n;
            double a=at(x,i);
            sums[id]+=soft ? std::exp(a) : (a-means[id])*(a-means[id]);
        }
        compare(cmd,y,m*n*k,[&](unsigned i) {
            size_t id=(i/(n*k))*n+i%n;
            double mean=means[id],sum=sums[id];
            unsigned j=i/n%k;
            double v=(at(x,i)-mean)/std::sqrt(sum/k+p.epsilon);
            return soft ? std::exp(at(x,i))/sum : affine ? v*at(g,j)+at(b,j) : v;
        });
    }
    void conv(unsigned h,unsigned w,unsigned c,unsigned m) {
        Batch cmd(device,8<<20),denied(device,1);
        constexpr unsigned batch=2;
        auto x=input(batch*c*h*w),weights=input(m*c*9),bias=input(m),y=output(batch*m*h*w);
        Shape p{m,w,c,h};
        assert(!denied.winograd(half,p,batch,x,weights,bias,y));
        assert(!cmd.winograd(half,p,batch,x,weights,bias,x));
        // At most 32 tiles per band. Exercise plane reuse, partial tiles,
        // unequal channel counts and the transition between images.
        assert(cmd.winograd(half,p,batch,x,weights,bias,y,32*64*(c+m)));
        compare(cmd,y,batch*m*h*w,[&](unsigned i) {
            unsigned channel=i/w/h%m,image=i/w/h/m;
            double v=at(bias,channel);
            for (unsigned j=0;j<c;j++) for (unsigned r=0;r<3;r++) for (unsigned s=0;s<3;s++) {
                unsigned row=i/w%h+r-1,col=i%w+s-1;
                if (row<h && col<w) v+=at(x,((image*c+j)*h+row)*w+col)*
                    at(weights,((channel*c+j)*3+r)*3+s);
            }
            return v;
        });
    }
    void nativeRows() {
        using elden::native::Op;
        constexpr unsigned m=5,k=79;
        for (auto op:{Op::Sum,Op::Mean,Op::Maximum,Op::Dot,Op::Gemv,Op::RMS,Op::Layer,Op::Softmax}) {
            Batch cmd(device,1<<20);
            auto x=input(m*k),w=input(m*k),b=input(k);
            unsigned n=op>=Op::Sum ? m : m*k;
            auto y=output(n);
            elden::native::Plan p{m,1,1,k,0,.001f};
            assert(cmd.run(op,half,p,x,op==Op::Softmax ? nil : w,op==Op::Softmax ? nil : b,y));
            compare(cmd,y,n,[&](unsigned i) {
                unsigned r=(op>=Op::Sum ? i : i/k)*k;
                double total=0,squares=0,dot=0,expSum=0,largest=-INFINITY;
                for (unsigned j=0;j<k;j++) {
                    double a=at(x,r+j);
                    total+=a; squares+=a*a; expSum+=std::exp(a);
                    largest=std::max(largest,a);
                    dot+=a*at(w,op==Op::Dot ? r+j : j);
                }
                if (op==Op::Softmax) return std::exp(at(x,i))/expSum;
                if (op==Op::Sum) return total;
                if (op==Op::Mean) return total/k;
                if (op==Op::Maximum) return largest;
                if (op==Op::Gemv || op==Op::Dot) return dot;
                double mean=op==Op::Layer ? total/k : 0;
                return (at(x,i)-mean)/std::sqrt(squares/k-mean*mean+p.epsilon)*at(w,i%k)+at(b,i%k);
            });
        }
    }
    void projections() {
        using elden::native::Op;
        for (auto op:{Op::NN,Op::NT}) for (unsigned axis:{1u,2u}) {
            unsigned m=axis==1 ? 13 : 64,n=axis==1 ? 29 : 64,k=axis==1 ? 37 : 32,z=2;
            Batch cmd(device,0);
            auto x=input(z*m*k),w=input(z*n*k),b=input(axis==1 ? m : n),y=output(z*m*n);
            elden::native::Plan p{n,m,z,k,axis};
            assert(cmd.run(op,half,p,x,w,b,y));
            compare(cmd,y,z*m*n,[&](unsigned i) {
                double v=at(b,axis==1 ? (i/n)%m : i%n);
                for (unsigned j=0;j<k;j++)
                    v+=at(x,(i/n)*k+j)*at(w,(i/(m*n))*n*k+(op==Op::NT ? (i%n)*k+j : j*n+i%n));
                return v;
            });
        }
    }
    void run() {
        nativeRows();
        projections();
        for (bool b:{false,true}) {
            gemm(32,64,40,b);
            gemm(128,64,72,b,2);
            gemm(33,35,37,b);
            gemm(5,7,3,b);
            gemm(11,29,15,b,3);
            rows(37,1,b);
            rows(17,5,b);
            rows(127,19,b);
            rows(1,8,b);
            rows(4099,1,b,false);
            rows(65537,1,b,false);
        }
        conv(1,1,3,5);
        conv(13,19,7,11);
        conv(8,16,8,32);
        printf("Metal fp%zu cases=%u max_abs=%.9g\n",8*sizeof(T),cases,peak);
    }
};
int main() {
    @autoreleasepool {
        Device device;
        assert(device.metal);
        Check<float>{device}.run();
        Check<_Float16>{device}.run();
    }
}
