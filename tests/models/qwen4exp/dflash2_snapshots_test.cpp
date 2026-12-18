// Exercise snapshot ownership, expiry and wrapped transfers without a CUDA device.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "basalt/models/qwen4exp/decode/dflash2_snapshots.hpp"
#include <cassert>
#include <cstring>
#include <cstdio>
using namespace basalt::core;
using namespace std::chrono_literals;
int main() {
    DraftSnapshots c;
    using Ticket = DraftSnapshots::Ticket;
    Ticket a, b, d;
    auto t = DraftSnapshots::Clock::time_point{};
    auto save = [&](Ticket& id, int value, int sec, size_t size=4) {
        assert(c.save(id, {11, 15}, size, [&](uint8_t* p) { std::memset(p, value, size); return true; }, t+sec*1s));
    };
    auto lookup = [&](Ticket id, int sec, int pos=15) {
        DraftSpan s;
        int value=-1;
        assert(c.restore(id, pos, s, [&](uint8_t* p, size_t n, DraftSpan range) {
            assert(range.lo==11 && range.hi==pos && n==4);
            value=*p;
            return true;
        }, t+sec*1s));
        assert(s.hi==pos && s.lo==(value<0 ? pos:11));
        return value;
    };
    save(a,1,0); assert(!a);
    c.configure(8,10);
    save(a,1,0); save(b,2,1);
    assert(lookup(a,2)==1);
    save(d,3,3);
    assert(lookup(b,4)==-1 && lookup(a,5)==1 && lookup(d,5)==3);
    assert(c.bytes()==8 && c.stats.evicted==1);
    assert(lookup(a,6,14)==-1);
    assert(lookup(a,14)==1 && lookup(d,15)==-1 && lookup(a,16)==1);
    assert(c.stats.expired==1);
    a.reset(); save(a,4,17);
    assert(c.stats.retired==1 && lookup(a,18)==4);
    save(b,5,19,9); assert(!b && c.bytes()==4);
    assert(!c.save(b,{11,15},4,[](uint8_t*){return false;},t+20s));
    assert(!b);
    DraftSpan fail;
    assert(!c.restore(a,15,fail,[](auto...){return false;},t+21s));
    assert(fail.lo==15);
    c.configure(8,10); assert(lookup(a,22)==-1);
    c.configure(8,0); assert(!c.enabled());
    DraftSpan span;
    span.append(100,3000,2048); assert(span.lo==1052 && span.hi==3100);
    span.mount(3000); assert(span.lo==1052 && span.hi==3000);
    span.mount(900); assert(span.lo==900 && span.hi==900);
    span.append(950,15,2048); assert(span.lo==950 && span.hi==965);
    span.append(960,10,2048); assert(span.lo==950 && span.hi==970);
    for(int lo=0;lo<90;++lo) for(int n=1;n<=13;++n){
        constexpr int cap=13, row=3, planes=6;
        uint8_t src[planes][cap*row], dst[planes][cap*row]={};
        std::vector<uint8_t> payload(planes*row*n);
        for(int p=0;p<planes;++p) for(int j=0;j<cap*row;++j) src[p][j]=uint8_t(p*cap*row+j+1);
        for(bool saving:{true,false}) {
            assert(draft_stripes({lo,lo+n},cap,row,[&](size_t off,size_t h,size_t width){
                for(int p=0;p<planes;++p){
                    auto host=payload.data()+p*n*row+h;
                    if(saving) std::memcpy(host,src[p]+off,width);
                    else std::memcpy(dst[p]+off,host,width);
                }
                return true;
            }));
        }
        for(int p=0;p<planes;++p)for(int j=0;j<cap*row;++j)
            assert(dst[p][j]==(((j/row-lo%cap+cap)%cap<n)?src[p][j]:0));
    }
    puts("PASS: LRU, idle TTL, identity, capacity, failures, rewind, 1170 ring layouts");
}
