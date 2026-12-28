// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run the production scheduling loops against a deterministic command
// recorder. This tests ordering and failure paths, not hardware timing.
#define ELDEN_SIMDGROUP_TRIAL
#include "Unified.h"
#include "Transport.h"
#include <cassert>
#include <mach/mach_time.h>
#include <new>
#include <vector>

using VkCommandBuffer=const char *;
namespace adreno {
struct Device {};
struct Queue {std::vector<uint64_t> waits;};
bool wait(Device *,Queue *q,uint64_t f,uint64_t) {q->waits.push_back(f);return true;}
bool lost(Device *) {return false;}
bool newestFault(Queue *) {return false;}
uint64_t hostTime(Device *,uint64_t t) {return t;}
}
namespace elden {
struct TestQueue {
    bool queued=true;
    unsigned pending=0,drains=0;
    uint64_t serial=0;
    std::vector<uint8_t> storage=std::vector<uint8_t>(ELDEN_QBYTES);
    void *payload(unsigned j) {return storage.data()+j*ELDEN_DMA_BYTES;}
    bool post(unsigned i,unsigned) {assert(i==pending && i<4);++pending;return true;}
    bool pop(uint64_t (&stats)[ELDEN_QFIELDS]) {
        assert(pending);
        --pending;
        stats[0]=++serial;
        return true;
    }
    void drain() {++drains;pending=0;}
};
TestQueue &queueSession() {static TestQueue q;return q;}

namespace compute {
uint64_t micros(uint64_t v) {return v;}
struct Segment {
    Product product{};
    Planes planes{};
    PlaneCosts *planeCosts=nullptr;
    Balance *balance=nullptr;
    Comparison comparison{};
    unsigned packets=4,geometry[4]{};
    VkCommandBuffer commands="full",prefix="prefix",reuseW=nullptr,reuseX=nullptr;
    VkCommandBuffer prepares[4]={"a","b","c","d"},stores[4]={"A","B","C","D"};
    VkCommandBuffer checks[4]={"1","2","3","4"};
    struct Slice {void *contents;};
    Slice stamps{},conversion{};
};
}
}
#include "Queue.inc"

using namespace elden::compute;
int main() {
    assert(setenv("ELDEN_COMPUTE_PROFILE","parallel",1)==0);
    Segment s;
    uint64_t ticks[2]{};
    s.stamps.contents=ticks;
    std::vector<float> stats(32+4*32*16);
    s.conversion.contents=stats.data();
    for (unsigned j=32;j<stats.size();j+=4) stats[j]=1;
    Balance balance;
    s.balance=&balance;
    std::atomic<int> state{1};
    s.product={32,2048,2048,0,64,Format::Half,2,4096,nullptr,nullptr,nullptr,&state};
    auto &dma=elden::queueSession();
    adreno::Device gpu;
    adreno::Queue q;
    ReuseScope reuse{};
    unsigned submissions=0,companions=0,fail=0;
    auto submit=[&](const VkCommandBuffer *items,unsigned count,bool overlap) -> uint64_t {
        ++submissions;
        if (submissions==1) {
            assert(count==4 && !overlap);
            for (unsigned i=0;i<count;i++) assert(items[i]==s.prepares[i]);
        } else if (submissions==2) {
            assert(count==1 && items[0]==s.prefix && overlap && q.waits.empty());
            companions=2;
        } else {
            assert(submissions==3 && !overlap && count==2 && !dma.pending);
            assert(items[0]==s.stores[1] && items[1]==s.stores[3]);
        }
        return submissions==fail ? 0 : submissions;
    };
    assert(executeRing(s,&gpu,&q,reuse,0,submit,companions));
    assert(submissions==3 && dma.serial==4 && (q.waits==std::vector<uint64_t>{1,3}));
    for (fail=1;fail<=3;fail++) {
        submissions=companions=0;
        q.waits.clear();
        disabled=false;
        assert(!executeRing(s,&gpu,&q,reuse,0,submit,companions));
        assert(submissions==fail && disabled && dma.drains==fail);
        if (fail>1) assert(q.waits.back()==fail-1);
    }
    disabled=false;
    PlaneCosts costs;
    s.planeCosts=&costs;
    s.planes.rows=32;s.planes.cols=32;s.planes.depth=32;s.planes.batches=16;
    // A short final wave must consume only the slots it actually owns.
    for (unsigned count=2;count<=16;count++) for (int audit:{0,1}) {
        costs.qualified=audit ? 0 : 1;
        s.planes.remote=count;
        std::fill(stats.begin(),stats.end(),0);
        for (unsigned j=0;j<32*count;j++) stats[j*4]=1;
        std::vector<VkCommandBuffer> commands;
        q.waits.clear();
        uint64_t before=dma.serial;
        submissions=0;
        auto record=[&](VkCommandBuffer prior,VkCommandBuffer cb) {
            if (prior) commands.push_back(prior);
            commands.push_back(cb);
            return ++submissions;
        };
        assert(executePlanes(s,&gpu,&q,record));
        assert(submissions==s.planes.waves()+2 && dma.serial==before+count);
        assert(commands.size()==2*s.planes.waves()+1 && costs.qualified==1);
        assert(commands[0]==s.prepares[0] && commands[1]==(audit ? s.commands : s.prefix));
        for (unsigned w=0;w<s.planes.waves();w++) {
            if (w) assert(commands[2*w+1]==s.prepares[w]);
            assert(commands[2*w+2]==(audit ? s.checks[w] : s.stores[w]));
        }
    }
    puts("PASS grouped DMA, partial waves, prefix overlap and failed submissions");
}
