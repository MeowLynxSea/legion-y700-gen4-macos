// SPDX-License-Identifier: BSD-2-Clause-Patent
// A deliberately closed language for direct scalar AIR kernels. Visit each
// loop symbolically once. Unknown control flow, intrinsics and storage reject
// the entire candidate. Keep the original translation in all cases.
#include "ComputeContract.h"
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Dominators.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ValueTracking.h>
#include <map>
#include <set>
#include <tuple>

namespace elden::native {
namespace {
using namespace llvm;
using Id=unsigned;
struct Reject {};
void need(bool ok) { if (!ok) throw Reject{}; }

// Intern expressions by exact structural equality, not by a fingerprint.
// Integer indexing and floating point algebra have distinct opcodes.
enum Expr { Lit, Param, Pos, Extent, Index, Acc, Result, Read, Narrow,
            Plus, Times, Add, Mul, Sub, Div, Max, Exp, Rsqrt, Convert, Less, Both, Equal };
struct Algebra {
    std::map<std::tuple<Expr,Id,Id>,Id> ids;
    std::map<Id,Field> fields;
    Id node(Expr op,Id a,Id b=0) {
        if ((op==Plus || op==Times || op==Add || op==Mul || op==Max || op==Both || op==Equal) && b<a)
            std::swap(a,b);
        return ids.try_emplace({op,a,b},ids.size()+1).first->second;
    }
    Id field(Field f) {
        Id i=node(f.source==literal ? Lit : f.source==grid ? Extent : Param,f.source,f.value);
        fields[i]=f;
        return i;
    }
    Id lit(unsigned n) {return field({literal,n});}
    Id at(Id row,Id stride,Id col) {return node(Plus,node(Times,row,stride),col);}
    Id read(unsigned slot,Id i) {return node(Read,slot,i);}
    Id plus(Id a,Id b) {return node(Add,a,b);}
    Id mul(Id a,Id b) {return node(Mul,a,b);}
};

struct Proof : Algebra {
    struct Iter {
        Loop *loop=nullptr;
        PHINode *counter=nullptr,*carry=nullptr;
        Id init=0,step=0,bound=0;
    };
    Contract c;
    std::map<Value*,Id> symbols;
    std::map<Value*,unsigned> slots;
    std::set<unsigned> reads;
    std::set<Id> positive,eps;
    std::vector<Iter> loops;
    Id position[3]={node(Pos,0),node(Pos,1),node(Pos,2)};
    Id dims[3]={field({grid,0}),field({grid,1}),field({grid,2})};
    Value *coord=nullptr,*size=nullptr;
    Loop *writer=nullptr;
    Id output=0,address=0,padding=0;
    unsigned loads=0;
    Id value(Value *v) {
        if (auto *n=dyn_cast<ConstantInt>(v)) {
            need(n->getBitWidth()==32);
            return lit(n->getZExtValue());
        }
        if (auto *n=dyn_cast<ConstantFP>(v)) {
            need(n->getType()->isFloatTy());
            Id f=lit(n->getValueAPF().bitcastToAPInt().getZExtValue());
            eps.insert(f);
            return f;
        }
        need(symbols.contains(v));
        return symbols.at(v);
    }
    unsigned slot(Value *v) {
        need(slots.contains(v));
        return slots.at(v);
    }
    std::pair<unsigned,Id> access(Value *ptr,Type *ty) {
        auto *g=dyn_cast<GetElementPtrInst>(ptr);
        need(g && g->getPointerAddressSpace()==1 && g->getNumIndices()==1 &&
             g->getSourceElementType()==ty && (ty->isHalfTy() || ty->isFloatTy()));
        unsigned bytes=ty->isHalfTy() ? 2 : 4;
        need(!c.unit || c.unit==bytes);
        c.unit=bytes;
        auto *z=dyn_cast<ZExtInst>(g->getOperand(1));
        need(z && z->getSrcTy()->isIntegerTy(32) && z->getDestTy()->isIntegerTy(64));
        return {slot(g->getPointerOperand()),value(z->getOperand(0))};
    }
    Id load(LoadInst *l) {
        need(l->isSimple());
        auto *ty=l->getType();
        if (l->getPointerAddressSpace()==2) {
            need(ty->isFloatTy() || ty->isIntegerTy(32));
            int64_t offset=0;
            auto *base=GetPointerBaseWithConstantOffset(l->getPointerOperand(),offset,l->getModule()->getDataLayout());
            need(offset>=0 && offset<=60 && !(offset%4));
            Id i=field({slot(base),unsigned(offset)});
            if (ty->isFloatTy()) eps.insert(i);
            return i;
        }
        auto [s,i]=access(l->getPointerOperand(),ty);
        reads.insert(s);
        ++loads;
        return read(s,i);
    }
    Id expression(Instruction &i) {
        auto arg=[&](unsigned n){return value(i.getOperand(n));};
        if (auto *l=dyn_cast<LoadInst>(&i)) return load(l);
        if (auto *e=dyn_cast<ExtractElementInst>(&i)) {
            auto *idx=dyn_cast<ConstantInt>(e->getIndexOperand());
            need(idx && idx->getBitWidth()<=64 && idx->getZExtValue()<3 && i.getType()->isIntegerTy(32));
            auto *v=e->getVectorOperand();
            need(v==coord || v==size);
            return (v==coord ? position : dims)[idx->getZExtValue()];
        }
        if (auto *cmp=dyn_cast<ICmpInst>(&i)) {
            need(cmp->getOperand(0)->getType()->isIntegerTy(32));
            if (cmp->getPredicate()==CmpInst::ICMP_EQ) return node(Equal,arg(0),arg(1));
            if (cmp->getPredicate()==CmpInst::ICMP_ULT) return node(Less,arg(0),arg(1));
            if (cmp->getPredicate()==CmpInst::ICMP_UGT) return node(Less,arg(1),arg(0));
            throw Reject{};
        }
        if (auto *s=dyn_cast<SelectInst>(&i)) {
            need(i.getType()->isIntegerTy(1) && isa<ConstantInt>(s->getFalseValue()) &&
                 cast<ConstantInt>(s->getFalseValue())->isZero());
            return node(Both,arg(0),arg(1));
        }
        if (i.getType()->isIntegerTy(32)) {
            if (i.getOpcode()==Instruction::Add) return node(Plus,arg(0),arg(1));
            if (i.getOpcode()==Instruction::Mul) return node(Times,arg(0),arg(1));
        }
        if (auto *n=dyn_cast<FPTruncInst>(&i)) {
            need(n->getSrcTy()->isFloatTy() && n->getDestTy()->isHalfTy());
            return node(Narrow,arg(0));
        }
        need(i.getType()->isFloatTy());
        if (isa<FPExtInst>(&i)) {
            need(i.getOperand(0)->getType()->isHalfTy() && isa<LoadInst>(i.getOperand(0)));
            return arg(0);
        }
        need(isa<FPMathOperator>(&i) && i.isFast());
        switch (i.getOpcode()) {
            case Instruction::FAdd: return plus(arg(0),arg(1));
            case Instruction::FMul: return mul(arg(0),arg(1));
            case Instruction::FSub: return node(Sub,arg(0),arg(1));
            case Instruction::FDiv: return node(Div,arg(0),arg(1));
            default: break;
        }
        auto *call=dyn_cast<CallInst>(&i);
        need(call && call->getCalledFunction() && call->getCalledFunction()->isDeclaration() &&
             !call->hasOperandBundles());
        auto name=call->getCalledFunction()->getName();
        if (call->arg_size()==2 && name=="air.fast_fmax.f32") return node(Max,arg(0),arg(1));
        need(call->arg_size()==1);
        if (name=="air.convert.f.f32.u.i32") return node(Convert,arg(0));
        if (name=="air.fast_exp.f32") return node(Exp,arg(0));
        if (name=="air.fast_rsqrt.f32") return node(Rsqrt,arg(0));
        throw Reject{};
    }

    void enter(Loop *loop,BasicBlock *pred) {
        need(loops.size()<3 && loop->getLoopLatch() && loop->getExitingBlock()==loop->getLoopLatch());
        unsigned id=loops.size();
        Iter it{loop};
        for (auto &phi:loop->getHeader()->phis()) {
            need(phi.getNumIncomingValues()==2);
            auto init=value(phi.getIncomingValueForBlock(pred));
            if (phi.getType()->isIntegerTy(32)) {
                need(!it.counter && init==lit(0));
                it.counter=&phi;
                symbols[&phi]=node(Index,id);
            } else {
                need(phi.getType()->isFloatTy() && !it.carry);
                it.carry=&phi;
                it.init=init;
                symbols[&phi]=node(Acc,id);
            }
        }
        need(it.counter!=nullptr);
        loops.push_back(it);
    }
    void leave(Loop *loop,BranchInst *br) {
        need(br->isConditional() && br->getSuccessor(1)==loop->getHeader());
        auto *test=dyn_cast<ICmpInst>(br->getCondition());
        need(test && test->getPredicate()==CmpInst::ICMP_EQ);
        unsigned id=0;
        while (id<loops.size() && loops[id].loop!=loop) ++id;
        need(id<loops.size());
        auto &it=loops[id];
        auto back=[&](PHINode *p){return p->getIncomingValueForBlock(br->getParent());};
        Id inc=value(back(it.counter));
        need(inc==node(Plus,node(Index,id),lit(1)) && value(test->getOperand(0))==inc);
        it.bound=value(test->getOperand(1));
        need(fields.contains(it.bound));
        if (it.carry) {
            auto *v=back(it.carry);
            need(isa<Instruction>(v) && loop->contains(cast<Instruction>(v)));
            it.step=value(v);
            symbols[v]=node(Result,id);
        }
    }
    BasicBlock *branch(BranchInst *br,Loop *loop) {
        if (loop && loop->getLoopLatch()==br->getParent()) {
            leave(loop,br);
            return br->getSuccessor(0);
        }
        if (br->isUnconditional()) return br->getSuccessor(0);
        auto *yes=br->getSuccessor(0),*no=br->getSuccessor(1);
        if (auto *cmp=dyn_cast<ICmpInst>(br->getCondition())) {
            Id a=value(cmp->getOperand(0)),b=value(cmp->getOperand(1));
            if (cmp->getPredicate()==CmpInst::ICMP_EQ && b==lit(0) && fields.contains(a)) {
                positive.insert(a);
                return no;
            }
            if (cmp->getPredicate()==CmpInst::ICMP_UGT) std::swap(a,b);
            need(!loads && !output && loops.empty() && value(cmp)==node(Less,a,b) &&
                 fields.contains(b) && no->size()==1 && isa<ReturnInst>(no->getTerminator()));
            for (unsigned i=0;i<3;i++) if (a==position[i]) {
                need(!(c.guards&(1u<<i)));
                c.axes[i]=fields.at(b);
                c.guards|=1u<<i;
                return yes;
            }
            throw Reject{};
        }
        // Padding skips precisely one update. The bypass must carry the
        // unmodified partial sum and both edges must meet at the latch.
        need(loop && loops.size()==3 && !padding && !output && loop==loops[2].loop &&
             no==loop->getLoopLatch() && yes->getSingleSuccessor()==no && yes->getSinglePredecessor()==br->getParent());
        auto *phi=dyn_cast<PHINode>(&no->front());
        need(phi && phi->getNumIncomingValues()==2 && !isa<PHINode>(phi->getNextNode()) &&
             phi->getIncomingValueForBlock(br->getParent())==loops[2].carry &&
             loops[2].carry && loops[2].carry->getIncomingValueForBlock(no)==phi);
        padding=value(br->getCondition());
        return yes;
    }
    void walk(Function &f,LoopInfo &info) {
        std::set<BasicBlock*> visited;
        BasicBlock *pred=nullptr,*bb=&f.getEntryBlock();
        while (true) {
            need(visited.insert(bb).second);
            auto *loop=info.getLoopFor(bb);
            bool header=loop && loop->getHeader()==bb;
            if (header) enter(loop,pred);
            for (auto &i:*bb) {
                if (auto *p=dyn_cast<PHINode>(&i)) {
                    if (!header) symbols[p]=value(p->getIncomingValueForBlock(pred));
                } else if (auto *s=dyn_cast<StoreInst>(&i)) {
                    need(s->isSimple() && !output);
                    auto *v=s->getValueOperand();
                    auto [dst,index]=access(s->getPointerOperand(),v->getType());
                    c.y=dst;
                    output=value(v);
                    address=index;
                    writer=loop;
                } else if (!i.isTerminator() && !isa<GetElementPtrInst,ZExtInst>(i)) symbols[&i]=expression(i);
            }
            if (isa<ReturnInst>(bb->getTerminator())) break;
            auto *br=dyn_cast<BranchInst>(bb->getTerminator());
            need(br!=nullptr);
            pred=bb;
            bb=branch(br,loop);
        }
    }
    Op classify(unsigned a,unsigned b,unsigned bias) {
        const auto x=position[0],y=position[1],z=position[2];
        const auto w=field(c.axes[0]),h=field(c.axes[1]),k=loops[0].bound;
        const auto i=node(Index,0),j=node(Index,1),l=node(Index,2);
        const auto acc=node(Acc,0),s=node(Result,0),t=node(Result,1);
        auto writes=[&](Id v){return output==(c.unit==2 ? node(Narrow,v) : v);};
        auto step=[&](unsigned n,Id v){return loops[n].step==plus(node(Acc,n),v);};
        if (padding) {
            if (writer || loads!=3 || bias==absent || !writes(s) ||
                loops[1].loop->getParentLoop()!=loops[0].loop || loops[2].loop->getParentLoop()!=loops[1].loop ||
                loops[1].bound!=lit(3) || loops[2].bound!=lit(3) || loops[0].init!=read(bias,z) ||
                loops[1].init!=acc || loops[2].init!=node(Acc,1) || loops[0].step!=t ||
                loops[1].step!=node(Result,2) || address!=at(at(z,h,y),w,x)) return Op::None;
            auto dx=node(Plus,node(Plus,x,lit(UINT32_MAX)),l);
            auto dy=node(Plus,node(Plus,y,lit(UINT32_MAX)),j);
            auto input=read(a,at(at(i,h,dy),w,dx));
            auto weight=read(b,at(at(at(z,k,i),lit(3),j),lit(3),l));
            if (padding==node(Both,node(Less,dx,w),node(Less,dy,h)) && step(2,mul(input,weight))) return Op::Spatial;
            return Op::None;
        }
        for (auto &it:loops) if (it.bound!=k || it.loop->getParentLoop()) return Op::None;
        auto channel=[&](Id index){return at(at(y,k,index),w,x);};
        Id finalIndex=node(Index,loops.size()-1);
        bool strided=loops.size()>=2 && address==channel(finalIndex);
        auto row=[&](Id index){return read(a,strided ? channel(index) : at(x,k,index));};
        const auto depth=node(Convert,k),zero=lit(0),negInf=lit(0xff800000);
        if (loops.size()==1 && !writer && b!=absent && loads==reads.size()) {
            // A 1x1 projection in either channel order is a dense product
            // with a per-row or per-column bias. Do not assume either axis.
            for (unsigned batch:{0u,4u}) {
                auto r=batch ? at(z,h,y) : y;
                if (address!=at(r,w,x)) continue;
                auto lhs=read(a,at(r,k,i));
                auto nn=read(b,at(batch ? at(z,k,i) : i,w,x));
                auto nt=read(b,at(batch ? at(z,w,x) : x,k,i));
                Op op=step(0,mul(lhs,nn)) ? Op::NN : step(0,mul(lhs,nt)) ? Op::NT : Op::None;
                if (op==Op::None) continue;
                if (bias==absent && loops[0].init==zero && writes(s)) {
                    c.matrix=batch;
                    return op;
                }
                if (bias!=absent) for (unsigned axis:{1u,2u}) {
                    auto offset=read(bias,axis==1 ? y : x);
                    if ((loops[0].init==offset && writes(s)) ||
                        (loops[0].init==zero && writes(plus(s,offset)))) {
                        c.matrix=batch|axis;
                        return op;
                    }
                }
            }
        }
        if (loops.size()==1 && !writer && bias==absent) {
            if (b!=absent && loads==2 && loops[0].init==zero && writes(s)) {
                if (address==x && step(0,mul(row(i),read(b,i)))) return Op::Gemv;
                if (address==x && step(0,mul(row(i),read(b,at(x,k,i))))) return Op::Dot;
            }
            if (b==absent && loads==1 && address==x) {
                if (loops[0].init==zero && step(0,row(i))) {
                    if (writes(s)) return Op::Sum;
                    if (writes(node(Div,s,depth))) return Op::Mean;
                }
                if (loops[0].init==negInf && loops[0].step==node(Max,acc,row(i)) && writes(s)) return Op::Maximum;
            }
        }
        if (loops.size()<2 || writer!=loops.back().loop || loops.back().carry ||
            (!strided && address!=at(x,k,finalIndex)) || loads!=loops.size()+reads.size()-1) return Op::None;
        c.strided=strided;
        if (loops.size()==3 && b==absent && loops[0].init==negInf && loops[1].init==zero &&
            loops[0].step==node(Max,acc,row(i)) && step(1,node(Exp,node(Sub,row(j),s))) &&
            writes(node(Div,node(Exp,node(Sub,row(l),s)),t))) return Op::Softmax;
        bool layer=loops.size()==3;
        auto center=[&](Id v){return layer ? node(Sub,row(v),node(Div,s,depth)) : row(v);};
        Id d=center(layer ? j : i),last=layer ? l : j;
        if (loops[0].init!=zero || (layer && (!step(0,row(i)) || loops[1].init!=zero)) ||
            !step(layer,mul(d,d))) return Op::None;
        for (Id e:eps) {
            Id inv=node(Rsqrt,plus(node(Div,layer ? t : s,depth),e));
            Id v=mul(center(last),inv);
            if (b!=absent) v=mul(v,read(b,last));
            if (bias!=absent) v=plus(v,read(bias,last));
            if (writes(v)) {
                c.epsilon=fields.at(e);
                return layer ? Op::Layer : Op::RMS;
            }
        }
        return Op::None;
    }
    Contract check(const compiler::EntryPoint &entry) {
        Function &f=*entry.function;
        std::set<unsigned> used;
        for (auto &input:entry.inputs) {
            auto *arg=input.argument;
            if (input.kind()=="buffer") {
                need(input.count()==1 && input.location()<literal && used.insert(input.location()).second);
                slots[arg]=input.location();
            } else {
                bool pos=input.kind()=="thread_position_in_grid";
                need(pos || input.kind()=="threads_per_grid");
                auto &v=pos ? coord : size;
                need(!v);
                v=arg;
                if (arg->getType()->isIntegerTy(32)) symbols[arg]=pos ? position[0] : dims[0];
            }
        }
        need(coord && used.size()>=2);
        DominatorTree tree(f);
        LoopInfo info(tree);
        walk(f,info);
        need(output && !loops.empty() && !reads.empty() && reads.size()<=3 && !reads.contains(c.y));
        for (auto &it:loops) need(it.bound!=0);
        for (auto i:positive) need(i==loops.front().bound);
        c.depth=fields.at(loops[0].bound);
        // An unguarded output may use an inline row pitch. Infer it from
        // the store and require exact equality to grid.x at dispatch.
        if (!(c.guards&1)) {
            for (auto [id,source]:fields)
                if (address==at(position[1],id,position[0]) ||
                    address==at(at(position[1],loops[0].bound,node(Index,loops.size()-1)),id,position[0])) {
                    c.axes[0]=source;
                    break;
                }
        }
        std::vector<unsigned> roles(reads.begin(),reads.end());
        roles.resize(3,absent);
        do {
            auto op=classify(roles[0],roles[1],roles[2]);
            if (op!=Op::None) {
                c.op=op; c.a=roles[0]; c.b=roles[1]; c.c=roles[2];
                return c;
            }
        } while (std::next_permutation(roles.begin(),roles.begin()+reads.size()));
        throw Reject{};
    }
};
} // namespace

static Contract recognize(const compiler::EntryPoint &entry) noexcept {
    // Avoid even constructing the expression interner for large, tiled,
    // texture-based or straight-line programs.
    try {
        auto &f=*entry.function;
        if (entry.inputs.size()>10 || f.size()<2 || f.size()>40 || f.getInstructionCount()>256) return {};
        unsigned buffers=0;
        bool position=false;
        for (auto &input:entry.inputs) {
            auto kind=input.kind();
            if (kind=="buffer") ++buffers;
            else if (kind=="thread_position_in_grid") position=true;
            else if (kind!="threads_per_grid") return {};
        }
        if (!position || buffers<2) return {};
        return Proof{}.check(entry);
    } catch (...) { return {}; }
}
} // namespace elden::native
