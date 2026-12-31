// SPDX-License-Identifier: BSD-2-Clause-Patent
// Execute the production Metal kernels. References use direct scalar math,
// including spatial cross-correlation with no Winograd transform.
#include "AdrenoCompute.h"
#include <cassert>
#include <cmath>
#include <random>
#include <vector>

using namespace elden::gpu;
// Both tiles compute the same values. Check the selected launch geometry
// separately, including what happens if the wide pipeline is unavailable.
struct Launch : Operations<Launch,elden::native::View> {
    bool allowWide=true;
    unsigned wide=0,small=0;
    bool encode(NSString *name,bool fp16,Shape,MTLSize grid,NSUInteger threads,
                std::initializer_list<Buffer>) {
        assert(fp16 && grid.depth==1);
        if ([name isEqual:@"wideProduct"]) {
            assert(threads==256 && grid.width==3 && grid.height==2);
            wide++;
            return allowWide;
        }
        assert([name isEqual:@"alignedProduct"]);
        assert(threads==64 && grid.width==6 && grid.height==4);
        small++;
        return true;
    }
    void verify() {
        using elden::native::Tile;
        auto schedule=[&](Tile tile) {
            wide=small=0;
            return product(true,{128,192,72,0},{1,128*72*2},{2,192*72*2},{3,128*192*2},1,{},tile);
        };
        assert(schedule(Tile::Block32) && wide==0 && small==1);
        assert(schedule(Tile::Block64) && wide==1 && small==0);
        allowWide=false;
        assert(!schedule(Tile::Block64) && wide==1 && small==0);
        assert(schedule(Tile::Automatic) && wide==1 && small==1);
    }
};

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
    void gemm(unsigned m,unsigned n,unsigned k,bool t,unsigned batches=1,unsigned pitch=0) {
        Batch cmd(device,0);
        unsigned step=pitch ? pitch : k;
        unsigned nx=(m*batches-1)*step+k,nw=(n*batches-1)*step+k;
        auto x=input(nx),w=input(nw),y=output(m*n*batches);
        Shape s{m,n,k,t,0,0,0,pitch};
        if (pitch) {
            assert(!cmd.product(half,s,input(nx-1),w,y,batches));
            assert(!cmd.product(half,s,x,input(nw-1),y,batches));
            assert(!cmd.product(half,{m,n,k,0,0,0,0,pitch},x,w,y,batches));
        }
        assert(!cmd.product(half,s,x,w,x));
        assert(!cmd.product(half,s,x,w,input(m*n-1)));
        assert(cmd.product(half,s,x,w,y,batches));
        compare(cmd,y,m*n*batches,[&](unsigned i) {
            double sum=0;
            for (unsigned j=0;j<k;j++) sum+=at(x,(i/n)*step+j)*at(w,(i/(m*n))*n*step+(t ? (i%n)*step+j : j*n+i%n));
            return sum;
        });
    }
    void transposeLeft(unsigned m,unsigned n,unsigned k,unsigned pitch) {
        Batch cmd(device,0);
        unsigned nx=(2*k-1)*pitch+m;
        auto x=input(nx),w=input(n*k*2),y=output(m*n*2);
        Shape s{m,n,k,2,0,0,0,pitch};
        assert(!cmd.product(half,s,input(nx-1),w,y,2));
        assert(!cmd.product(half,{m,n,k,2},x,w,y,2));
        assert(cmd.product(half,s,x,w,y,2));
        compare(cmd,y,m*n*2,[&](unsigned i) {
            double sum=0;
            unsigned off=i/(m*n)*k;
            for (unsigned j=0;j<k;j++)
                sum+=at(x,(off+j)*pitch+i/n%m)*at(w,(off+j)*n+i%n);
            return sum;
        });
    }
    void rows(unsigned k,unsigned n,bool soft,bool affine=true,unsigned budget=1<<20) {
        Batch cmd(device,budget);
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
        // At most 32 F2 or 14 F4 tiles per band. Exercise plane reuse, partial tiles,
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
    void matrixTiles() {
        using namespace elden::native;
        constexpr unsigned m=128,n=192,k=72;
        Plan plan{n,m,1,k};
        auto a=input(m*k),b=input(k*n),wide=output(m*n),small=output(m*n);
        Batch cmd(device,0);
        assert(cmd.run(Op::NN,half,plan,a,b,nil,wide,Tile::Block64));
        assert(cmd.run(Op::NN,half,plan,a,b,nil,small,Tile::Block32));
        auto ref=[&](unsigned i) {
            double sum=0;
            for (unsigned j=0;j<k;j++) sum+=at(a,(i/n)*k+j)*at(b,j*n+i%n);
            return sum;
        };
        compare(cmd,wide,m*n,ref);
        assert(agrees(wide.contents,small.contents,sizeof(T),m*n));
        assert(at(small,m*n)==T(123));
        Batch invalid(device,0);
        assert(!invalid.product(half,{m,n-32,k,0},a,b,wide,1,nil,Tile::Block64));
        assert(!invalid.product(half,{m,n,k-1,0},a,b,small,1,nil,Tile::Block32));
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
        if (half) {
            rows(1024,353,true,false);
            rows(1024,353,false,false);
            rows(1024,353,false,true);
            rows(1024,353,true,false,0); // statistics denied, same scalar result
            rows(640,576,false,false);   // short, no affine terms
            rows(640,576,false,true);
            conv(32,64,64,64);
        }
        conv(16,16,11,64);
        gemm(64,128,64,true,2,320);
        gemm(32,64,32,true,3,96);
        gemm(7,11,13,true,2,24);
        transposeLeft(64,128,128,320);
        transposeLeft(32,96,64,96);
        matrixTiles();
        printf("Metal fp%zu cases=%u max_abs=%.9g\n",8*sizeof(T),cases,peak);
    }
};
int main() {
    @autoreleasepool {
        Launch{}.verify();
        Device device;
        assert(device.metal);
        Check<float>{device}.run();
        Check<_Float16>{device}.run();
    }
}
