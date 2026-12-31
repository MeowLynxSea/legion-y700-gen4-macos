// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>
#include <initializer_list>

namespace elden::native {
// Optional suffix following all ISA images. Never changes the Turnip ABI.
// No pointers, names, precomputed runtime sizes or application identifiers.
enum class Op : uint32_t { None, NN, NT, Softmax, Layer, RMS, Sum, Mean, Maximum, Dot, Gemv, Spatial };
constexpr uint32_t literal=31, grid=32, absent=33, signature=0x314e4441;
struct Field {
    uint32_t source=literal, value=0;
};
struct Contract {
    uint32_t tag=signature;
    Op op=Op::None;
    uint32_t unit=0, a=absent, b=absent, c=absent, y=absent;
    Field axes[3]={{grid,0},{grid,1},{grid,2}}, depth{}, epsilon{};
    uint32_t strided=0; // [row,depth,column] reduction, exact output stride
    uint32_t guards=0, matrix=0; // low two bits: row/column bias, bit 2: batched
};
static_assert(sizeof(Contract)==80 && std::is_trivially_copyable_v<Contract>);

#ifdef ELDEN_GPU_PROFILE
// Extra suffix for matched diagnostic builds only. Never a dispatch proof.
struct ProfileInfo {
    static constexpr uint32_t signature=0x31465045;
    uint32_t tag=signature;
    uint32_t gates=0, instructions=0, blocks=0, inputs=0;
    uint32_t matrices=0, collectives=0, vectors=0, barriers=0;
};
#endif

struct Plan {
    uint32_t x=0,y=0,z=0,k=0,bias=0;
    float epsilon=0;
    uint64_t elements[4]={};
    bool strided=false;
    uint32_t pitch=0; // Interleaved input row stride in elements, zero for dense.
    bool transposeLeft=false;
};

enum class Tile { Automatic, Block32, Block64 };

struct Decision {
    Plan plan;
#ifdef ELDEN_GPU_PROFILE
    uint64_t qualification=0;
#endif
    std::atomic<int> state{0}; // 0 untested, 1 pending, 3 finishing, 2 faster, -1 declined
    Tile tile=Tile::Automatic; // Published once by the transition to state 2.
    // Geometry and a single agreeing output cannot prove the K reduction
    // order or the intermediate rounding of subsequent matrix products.
    bool begin(bool diagnostics) {
        if (matrix && !diagnostics) return false;
        int fresh=0;
        return state.compare_exchange_strong(fresh,1);
    }
    bool finish(unsigned winner,Tile chosen) {
        int pending=1;
        if (!state.compare_exchange_strong(pending,3)) return false;
        const bool publish=winner && !matrix;
        if (publish) tile=chosen;
        state.store(publish ? 2 : -1);
        return publish;
    }
    void cancel() {
        int pending=1;
        state.compare_exchange_strong(pending,0);
    }
    bool matrix=false;
    bool matches(const Plan &p) const {
        return plan.x==p.x && plan.y==p.y && plan.z==p.z && plan.k==p.k && plan.epsilon==p.epsilon &&
               plan.pitch==p.pitch && plan.transposeLeft==p.transposeLeft;
    }
};

// A complete probe owns two snapshots, plus an optional third for the
// smaller tile. Limit both the total output across batches and trial work.
inline bool matrixTrial(Op op,unsigned unit,const Plan &p) {
    if ((op!=Op::NN && op!=Op::NT) || unit!=2 || p.bias || !p.z || !p.x || !p.y || !p.k ||
        p.x%64 || p.y%64 || p.k%8) return false;
    uint64_t plane=uint64_t(p.x)*p.y;
    return plane<=(1u<<25)/p.z && plane*p.z<=(1ull<<32)/p.k;
}
inline bool compareTiles(Op op,unsigned unit,const Plan &p) {
    return matrixTrial(op,unit,p) && uint64_t(p.x)*p.y*p.z<=(1u<<22);
}

// Hypothesis for a diagnostic probe only. All dimensions, offsets, scaling,
// batch strides and the complete grid must agree. A descriptor cannot prove
// shader semantics. Do not turn this into a compiler contract.
inline bool interleavedProduct(const uint32_t (&d)[25],unsigned gx,unsigned gy,unsigned z,Plan &p) {
    const unsigned m=d[0],n=d[1],k=d[2],row=d[5];
    Plan q{m,n,z,k};
    if (z<2 || !matrixTrial(Op::NT,2,q) || gx!=m/64 || (gy!=n/64 && gy!=n/32) || row%8) return false;
    // NT gathers one head from both operands. TN gathers a head only
    // from the left operand, and consumes the complete dense right plane.
    const bool tn=d[4]!=row;
    const unsigned cols=tn ? n : k,rows=tn ? k : n;
    const unsigned rhs=tn ? 2*m : row;
    if (row/2<cols || row/2%cols || uint64_t(rhs)*(tn ? k : m)>UINT32_MAX ||
        uint64_t(row)*rows>UINT32_MAX) return false;
    const unsigned plane=2*m*n;
    const uint32_t expected[]={m,n,k,1,rhs,row,2*m,2*m,0,0,plane,plane,
        0x3f800000,0,z,rhs*(tn ? k : m),row*rows,plane,plane,1,1,0,0,1,k};
    if (memcmp(d,expected,sizeof d)) return false;
    q.transposeLeft=tn;
    q.pitch=row/2;
    q.elements[0]=(uint64_t(rows)*z-1)*q.pitch+cols;
    q.elements[1]=tn ? uint64_t(z)*m*k : (uint64_t(m)*z-1)*q.pitch+k;
    if (q.elements[0]>UINT32_MAX || q.elements[1]>UINT32_MAX) return false;
    q.elements[3]=uint64_t(m)*n*z;
    p=q;
    return true;
}

// Only encoder-owned immutable setBytes values may drive dispatch geometry.
// Guarded dimensions can cover a partial last workgroup, never a partial tensor.
template<class Read>
bool resolve(const Contract &c,const uint32_t (&extent)[3],Read read,Plan &p) {
    if (c.tag!=signature || c.op==Op::None || c.op>Op::Spatial || (c.unit!=2 && c.unit!=4) ||
        c.a>=literal || c.y>=literal || c.guards>7) return false;
    p={};
    if (c.strided && (c.strided!=1 || c.op<Op::Softmax || c.op>Op::RMS)) return false;
    p.strided=c.strided;
    uint32_t mask=0;
    for (auto s:{c.a,c.b,c.c,c.y}) {
        if (s==absent) continue;
        if (s>=literal || (mask&(1u<<s))) return false;
        mask|=1u<<s;
    }
    auto get=[&](Field f,uint32_t &v) {
        if (f.source==grid && f.value<3) v=extent[f.value];
        else if (f.source==literal) v=f.value;
        else if (f.source>=literal || (mask&(1u<<f.source)) || f.value>60 || (f.value&3) ||
                 !read(f.source,f.value,v)) return false;
        return true;
    };
    uint32_t d[3],eps;
    for (unsigned i=0;i<3;i++)
        if (!get(c.axes[i],d[i]) || !d[i] || d[i]>extent[i] ||
            (!(c.guards&(1u<<i)) && d[i]!=extent[i]) || d[i]>(1u<<24)) return false;
    if (!get(c.depth,p.k) || !p.k || p.k>(1u<<24) || !get(c.epsilon,eps)) return false;
    memcpy(&p.epsilon,&eps,4);
    if (!std::isfinite(p.epsilon) || p.epsilon<0) return false;
    p.x=d[0]; p.y=d[1]; p.z=d[2];
    uint64_t x=p.x,y=p.y,z=p.z,k=p.k;
    auto &n=p.elements;
    bool matrix=c.op==Op::NN || c.op==Op::NT;
    if (c.matrix && (!matrix || c.matrix>6 || (c.matrix&3)==3)) return false;
    if (c.op==Op::Spatial) {
        if (x*y>UINT32_MAX) return false;
        n[0]=x*y*k; n[1]=9*k*z; n[2]=z; n[3]=x*y*z;
    } else if (matrix) {
        if ((!(c.matrix&4) && z!=1) || x*k>UINT32_MAX || y*k>UINT32_MAX || x*y>UINT32_MAX) return false;
        n[0]=y*k*z; n[1]=x*k*z; n[3]=x*y*z;
        p.bias=c.matrix&3;
        if (p.bias) n[2]=(c.matrix&1) ? y : x;
    } else {
        if ((!p.strided && y!=1) || z!=1 || x*y>UINT32_MAX) return false;
        n[0]=x*y*k;
        n[3]=c.op>=Op::Sum ? x : n[0];
        if (c.op==Op::Dot) n[1]=x*k;
        if (c.op==Op::Gemv) n[1]=k;
        if (c.op==Op::Layer || c.op==Op::RMS) {
            if (c.b!=absent) n[1]=k;
            if (c.c!=absent) n[2]=k;
        }
    }
    for (auto v:n) if (v>UINT32_MAX/c.unit) return false;
    return (c.b==absent)==(!n[1]) && (c.c==absent)==(!n[2]);
}

// Capture only small inline parameters, tagged with the GPU address of the
// encoder's copy. A later offset, rebinding or eviction fails closed.
struct Constants {
    struct Entry {
        uint64_t address=0;
        unsigned slot=absent,size=0;
        unsigned char data[64];
    } values[4];
    unsigned next=0;
    void remember(unsigned slot,uint64_t address,const void *bytes,size_t n) {
        if (slot>=literal || !address || !bytes || n<4 || n>64) return;
        auto &v=values[next++%4];
        v.slot=slot; v.address=address; v.size=unsigned(n);
        memcpy(v.data,bytes,n);
    }
    bool read(unsigned slot,uint64_t address,uint64_t length,unsigned off,uint32_t &out) const {
        for (auto &v:values)
            if (v.slot==slot && v.address==address && v.size==length && off<=60 && off+4<=v.size) {
                memcpy(&out,v.data+off,4);
                return true;
            }
        return false;
    }
};

struct View {
    uint64_t address=0,length=0,host=0;
    explicit operator bool() const {return address!=0;}
    bool operator==(View b) const {return address==b.address;}
    bool overlaps(View b) const {
        if (!*this || !b) return false;
        auto overlap=[&](uint64_t x,uint64_t y){return x<=y ? y-x<length : x-y<b.length;};
        return overlap(address,b.address) || (host && b.host && overlap(host,b.host));
    }
};

// Both complete snapshots are owned by the recording, never read live
// application memory on completion. Include every candidate pass in time.
inline bool agrees(const void *reference,const void *candidate,unsigned unit,size_t count) {
    if (!reference || !candidate || !count || (unit!=2 && unit!=4)) return false;
    auto sample=[&](const void *data,size_t i) -> double {
        auto ptr=static_cast<const uint8_t *>(data)+i*unit;
        if (unit==2) { _Float16 v; memcpy(&v,ptr,2); return v; }
        float v; memcpy(&v,ptr,4); return v;
    };
    double norm=0,error=0,initial=sample(reference,0);
    bool varied=false;
    for (size_t i=0;i<count;i++) {
        double a=sample(reference,i),d=a-sample(candidate,i);
        if (!std::isfinite(d) || std::abs(d)>(unit==2 ? .0015 : .00002)*(1+std::abs(a))) return false;
        varied|=a!=initial;
        norm+=a*a; error+=d*d;
    }
    return varied && norm>0 && error<=norm*(unit==2 ? 1.e-6 : 4.e-10);
}

inline bool qualifies(const void *reference,const void *candidate,unsigned unit,size_t count,const void *timestamps) {
    if (!timestamps) return false;
    uint64_t t[4];
    memcpy(t,timestamps,sizeof t);
    return t[0] && t[0]<t[1] && t[1]<=t[2] && t[2]<t[3] && t[3]!=UINT64_MAX &&
           double(t[3]-t[2])<.9*double(t[1]-t[0]) && agrees(reference,candidate,unit,count);
}
// The second pair of candidate timestamps is present only with a second
// snapshot. Validate the faster candidate first to avoid a redundant CPU scan.
// Return 0 for the original, 1 for the primary and 2 for the alternate.
inline unsigned selectCandidate(const void *reference,const void *first,const void *second,
                                unsigned unit,size_t count,const void *timestamps) {
    if (!second) return qualifies(reference,first,unit,count,timestamps) ? 1 : 0;
    if (!timestamps) return 0;
    uint64_t t[6];
    memcpy(t,timestamps,sizeof t);
    if (!t[0] || t[0]>=t[1] || t[1]>t[2] || t[2]>=t[3] || t[3]>t[4] ||
        t[4]>=t[5] || t[5]==UINT64_MAX) return 0;
    uint64_t other[]={t[0],t[1],t[4],t[5]};
    bool faster=t[5]-t[4]<t[3]-t[2];
    if (faster && qualifies(reference,second,unit,count,other)) return 2;
    if (qualifies(reference,first,unit,count,t)) return 1;
    return !faster && qualifies(reference,second,unit,count,other) ? 2 : 0;
}
} // namespace elden::native
