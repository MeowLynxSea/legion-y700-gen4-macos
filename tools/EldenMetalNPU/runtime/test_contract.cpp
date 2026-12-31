// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "ComputeContract.h"
#include "Unified.h"
#include <cassert>
#include <limits>
using namespace elden::native;
static void tileSelection() {
    uint32_t d[]={1024,1024,64,1,2560,2560,2048,2048,0,0,2097152,2097152,
                  0x3f800000,0,2,2621440,2621440,2097152,2097152,1,1,0,0,1,64};
    Plan batch{};
    assert(interleavedProduct(d,16,16,2,batch));
    assert(batch.pitch==1280 && batch.elements[0]==2047*1280+64 &&
           batch.elements[1]==batch.elements[0] && batch.elements[3]==2097152);
    assert(!interleavedProduct(d,15,16,2,batch) && !interleavedProduct(d,16,16,1,batch));
    for (auto &word:d) {
        word^=1;
        assert(!interleavedProduct(d,16,16,2,batch));
        word^=1;
    }
    d[4]=d[5]=0xffffff80;
    assert(!interleavedProduct(d,16,16,2,batch));
    uint32_t tn[]={1024,64,1024,1,2048,2560,2048,2048,0,0,131072,131072,
                   0x3f800000,0,2,2097152,2621440,131072,131072,1,1,0,0,1,1024};
    assert(interleavedProduct(tn,16,2,2,batch) && batch.transposeLeft);
    assert(batch.pitch==1280 && batch.elements[0]==2047*1280+64 &&
           batch.elements[1]==2097152 && batch.elements[3]==131072);
    for (auto &word:tn) {
        word^=1;
        assert(!interleavedProduct(tn,16,2,2,batch));
        word^=1;
    }
    Plan shape{1024,1024,1,1024};
    assert(compareTiles(Op::NN,2,shape));
    assert(compareTiles(Op::NT,2,shape) && !compareTiles(Op::NN,4,shape));
    assert(!compareTiles(Op::NN,2,{1024,1024,1,1024,1}));
    assert(compareTiles(Op::NN,2,{1024,1024,2,1024}));
    assert(compareTiles(Op::NT,2,{1024,1024,4,1024}));
    assert(!compareTiles(Op::NT,2,{1024,1024,5,8}));
    assert(matrixTrial(Op::NT,2,{4096,4096,2,64}));
    assert(!matrixTrial(Op::NT,2,{4096,4096,3,64}));
    assert(!matrixTrial(Op::NT,2,{4096,4096,2,136}));
    assert(!matrixTrial(Op::NT,2,{4096,4096,0,8}));
    assert(!matrixTrial(Op::NN,2,{0xffffffc0,0xffffffc0,UINT32_MAX,8}));
    assert(!compareTiles(Op::NN,2,{992,1024,1,1024}));
    assert(!compareTiles(Op::NN,2,{1024,1056,1,1024}));
    assert(!compareTiles(Op::NN,2,{1024,1024,1,1025}));
    assert(compareTiles(Op::NN,2,{2048,2048,1,1024}));
    assert(!compareTiles(Op::NN,2,{2048,2048,1,1032}));
    assert(!compareTiles(Op::NN,2,{2048,2112,1,8}));

    _Float16 ref[]={1,-1,2}, bad[]={1,-1,3}, flat[]={1,1,1};
    // The wide kernel misses the 10% threshold but the smaller one clears it.
    uint64_t times[]={1,101,110,205,210,295};
    auto select=[&](const void *wide,const void *small) {
        return selectCandidate(ref,wide,small,2,3,times);
    };
    assert(select(ref,ref)==2 && select(ref,nullptr)==0);
    assert(select(ref,bad)==0 && select(bad,ref)==2);
    times[3]=190;
    assert(select(ref,ref)==1 && select(ref,nullptr)==1);
    assert(select(bad,ref)==2 && select(bad,bad)==0);
    times[5]=290;
    assert(select(ref,ref)==1); // prefer the existing kernel on a tie
    times[5]=280;
    assert(select(ref,bad)==1 && select(ref,ref)==2);
    assert(!selectCandidate(flat,flat,flat,2,3,times));
    assert(!selectCandidate(ref,ref,ref,2,3,nullptr));
    times[3]=200; times[5]=300;
    assert(!select(ref,ref)); // exactly 90% is insufficient
    times[3]=190; times[4]=189;
    assert(!select(ref,ref)); // overlapping windows
    times[4]=210; times[5]=UINT64_MAX;
    assert(!select(ref,ref));
}

static void fallback() {
    using elden::compute::Mode;
    using elden::compute::apple7;
    using elden::compute::route;
    static_assert(!apple7(1023) && apple7(1024));
    bool online=true;
    unsigned queries=0;
    auto ready=[&]{ ++queries;return online; };
    const bool family=apple7(1024);
    assert(route(false,ready)==Mode::GPU && !queries && family);
    assert(route(true,ready)==Mode::Parallel && queries==1 && family==apple7(1024));
    online=false;
    assert(route(true,ready)==Mode::Default && queries==2 && family==apple7(1024));

    // Even a timing win and a byte-identical first result must not grant
    // a matrix a reusable decision for different input values.
    Decision matrix;
    matrix.matrix=true;
    assert(!matrix.begin(false) && matrix.begin(true) && !matrix.begin(true));
    matrix.cancel();
    assert(matrix.begin(true));
    _Float16 ref[]={1,-1,2}, changed[]={1,-1,2};
    uint64_t t[]={1,101,120,150};
    auto choose=[&]{return selectCandidate(ref,changed,nullptr,2,3,t);};
    assert(choose()==1);
    assert(!matrix.finish(choose(),Tile::Block64));
    assert(matrix.state==-1 && !matrix.begin(true));
    for (float x:{NAN,INFINITY,-INFINITY}) {
        changed[0]=_Float16(x);
        assert(!choose() && !agrees(changed,ref,2,3) && !agrees(changed,changed,2,3));
    }
    Decision failed;
    assert(failed.begin(false) && !failed.finish(0,Tile::Automatic));
    assert(!failed.finish(1,Tile::Block32) && failed.state==-1);
    Decision ordinary;
    assert(ordinary.begin(false) && ordinary.finish(1,Tile::Automatic));
    ordinary.cancel();
    assert(!ordinary.finish(0,Tile::Automatic) && ordinary.state==2);
}

int main() {
    fallback();
    tileSelection();
    Contract c;
    c.op=Op::NT;
    c.unit=2;
    c.a=5; c.b=3; c.y=2;
    c.axes[0]={7,4}; c.axes[1]={7,0};
    c.depth={7,8};
    c.guards=3;
    Constants params;
    uint32_t shape[]={37,13,19}, extent[]={16,40,1};
    params.remember(7,104,shape,sizeof shape);
    shape[1]=42;
    auto read=[&](unsigned s,unsigned offset,uint32_t &v){return params.read(s,104,12,offset,v);};
    auto plan=[&](Contract input) {
        Plan p;
        return resolve(input,extent,read,p);
    };
    Plan p;
    assert(resolve(c,extent,read,p) && p.x==13 && p.y==37 && p.k==19);
    assert(p.elements[0]==37*19 && p.elements[1]==13*19 && p.elements[3]==37*13);
    assert(!params.read(7,112,12,0,p.x) && !params.read(7,104,8,0,p.x) && !params.read(7,104,12,12,p.x));
    c.guards=1; assert(!plan(c)); c.guards=3;
    c.y=5; assert(!plan(c)); c.y=2;
    c.depth={5,4}; assert(!plan(c));
    c.depth={7,8};
    extent[0]=12; assert(!plan(c)); extent[0]=16;
    extent[2]=2; assert(!plan(c));
    c.matrix=6; assert(!plan(c)); c.c=9;
    Plan batched;
    assert(resolve(c,extent,read,batched) && batched.elements[2]==13 && batched.elements[3]==962);
    c.matrix=0; c.op=Op::Spatial;
    Plan spatial;
    assert(resolve(c,extent,read,spatial) && spatial.elements[2]==2 && spatial.elements[1]==342);
    c.tag=0; assert(!plan(c)); c.tag=signature;
    c.depth={literal,0}; assert(!plan(c));
    c.depth={literal,1u<<24}; assert(!plan(c));
    c.depth={7,8}; c.axes[0]={grid,4}; assert(!plan(c));
    c.axes[0]={grid,0}; c.epsilon={literal,0x7fc00000}; assert(!plan(c));
    c.epsilon={}; assert(plan(c));
    for (unsigned i=0;i<4;i++) params.remember(i,300+i,shape,12);
    assert(!plan(c));
    Contract strided;
    strided.op=Op::Softmax; strided.unit=4; strided.a=4; strided.y=7;
    strided.depth={literal,39}; strided.strided=1;
    extent[2]=1;
    assert(resolve(strided,extent,read,p) && p.elements[3]==16*40*39);
    strided.strided=0; assert(!plan(strided));
    strided.strided=1; strided.op=Op::Sum; assert(!plan(strided));
    View a{256,32,512};
    assert(a.overlaps({0x1000,8,520}) && a.overlaps({252,8}) && !a.overlaps({288,1}));
    float ref[]={1,2,3}, test[]={1,2,3};
    uint64_t clocks[]={10,40,100,120};
    assert(qualifies(ref,test,4,3,clocks));
    test[2]=4; assert(!qualifies(ref,test,4,3,clocks));
    test[2]=std::numeric_limits<float>::infinity(); assert(!qualifies(ref,test,4,3,clocks));
    _Float16 halves[]={1,-1,2};
    assert(qualifies(halves,halves,2,3,clocks));
    clocks[3]=128; assert(!qualifies(ref,ref,4,3,clocks));
    clocks[2]=20; assert(!qualifies(ref,ref,4,3,clocks));
}
