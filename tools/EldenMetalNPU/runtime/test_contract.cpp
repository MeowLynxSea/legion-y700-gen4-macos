// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "ComputeContract.h"
#include <cassert>
#include <limits>
using namespace elden::native;
int main() {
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
