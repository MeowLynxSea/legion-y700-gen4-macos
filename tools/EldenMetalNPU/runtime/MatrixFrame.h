// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock=std::chrono::steady_clock;
using Half=_Float16;
static int sample(unsigned r,unsigned c,unsigned seed) {
    unsigned z=seed*0x51ed2705u+(r+1)*0x6719b4adu+(c+3)*0xc3910c8du;
    z=(z^(z>>16))*0x2c1b3c6du;
    return int((z^(z>>13))%129)-64;
}

struct Frame {
    unsigned n,rows,f;
    bool outside,dense,real;
    float alpha;
    float scale(unsigned r) const { return outside && r==rows-1 ? 1.f/8 : 1.f/32; }
    // Baseline and fallback cases also have exact half-precision partial
    // sums. The dense cases deliberately exercise float accumulation.
    int operand(unsigned r,unsigned c,unsigned seed) const {
        int x=sample(r,c,seed);
        return dense ? x : (x%2)*32;
    }
    int a(unsigned r,unsigned k) const { return operand(r,k%31,11+f); }
    int b(unsigned k,unsigned c) const { return operand(k%31,c,723+f/4); }
    Half fractional(unsigned r,unsigned c,bool left) const {
        // Include non-grid inputs, subnormals and a changing right operand.
        unsigned z=((left?r:r%31)+1)*0x7f4a7c15u+((left?c%31:c)+2)*0x91e10da5u;
        z+=(left?f+13:f/4+71)*0x41c64e6du;
        z=(z^(z>>16))*0x85ebca6bu;
        float range=left && f%3==1 ? 0.00005f : left && f%3==2 ? 0.025f : 2.f;
        return Half((int((z^(z>>13))%16777215)-8388607)*(range/8388608));
    }
    void fill(Half *x,bool left) const {
        for(unsigned r=0;r<(left?rows:n);++r) for(unsigned c=0;c<n;++c)
            x[r*n+c]=real ? fractional(r,c,left) : Half(left ? a(r,c)*scale(r) : b(r,c)*(1.f/32));
    }
    bool checkReal(const char *mode,const Half *z,size_t rs,size_t cs,long long us,
                   const double *direct=nullptr) const {
        std::vector<double> w(31*n),row(n);
        for(unsigned k=0;k<31;++k) for(unsigned c=0;c<n;++c)
            w[k*n+c]=double(fractional(k,c,false))*int((n+30-k)/31);
        unsigned bad=0,different=0,referenceDiff=0;
        double square=0,power=0;
        for(unsigned r=0;r<rows;++r) {
            std::fill(row.begin(),row.end(),0.);
            for(unsigned k=0;k<31;++k) {
                double x=fractional(r,k,true);
                for(unsigned c=0;c<n;++c) row[c]+=x*w[k*n+c];
            }
            for(unsigned c=0;c<n;++c) {
                double want=Half(row[c]),value=z[r*rs+c*cs],delta=value-want;
                if(direct && want!=Half(direct[r*n+c])) ++referenceDiff;
                if(!std::isfinite(value) || std::abs(delta)>0.001*std::abs(want)+0x1p-14) ++bad;
                if(delta!=0) ++different;
                power+=row[c]*row[c];
                square+=delta*delta;
            }
        }
        double relative=std::sqrt(square/power);
        printf("%s n=%u f=%u us=%lld different=%u relative_rms=%.8g bad=%u\n",
               mode,n,f,us,different,relative,bad);
        if(direct) printf("grouped_vs_direct different=%u\n",referenceDiff);
        return !referenceDiff && !bad && relative<0.00002;
    }
    // Repeat a prime-length inner dimension. Group the 31 residue classes
    // to compute an independent integer reference for every output.
    bool check(const char *mode,const Half *z,size_t rs,size_t cs,Clock::time_point start,Clock::time_point end=Clock::now()) const {
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(end-start).count();
        if(!z || !rs || !cs) return false;
        if(real) return checkReal(mode,z,rs,cs,us);
        std::vector<int> w(31*n),row(n);
        for(unsigned k=0;k<31;++k) for(unsigned c=0;c<n;++c)
            w[k*n+c]=b(k,c)*int((n+30-k)/31);
        unsigned bad=0;
        for(unsigned r=0;r<rows;++r) {
            std::fill(row.begin(),row.end(),0);
            for(unsigned k=0;k<31;++k) {
                int x=a(r,k);
                for(unsigned c=0;c<n;++c) row[c]+=x*w[k*n+c];
            }
            for(unsigned c=0;c<n;++c) {
                auto want=Half(row[c]*(scale(r)*alpha/32));
                if (z[r*rs+c*cs]!=want) {
                    if (!bad) printf("first row=%u col=%u want=%g got=%g\n",r,c,double(want),double(z[r*rs+c*cs]));
                    ++bad;
                }
            }
        }
        printf("%s n=%u f=%u us=%lld matched=%u bad=%u\n",mode,n,f,(long long)us,rows*n-bad,bad);
        return !bad;
    }
};
