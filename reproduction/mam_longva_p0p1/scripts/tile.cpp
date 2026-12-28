#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <vector>
using V=__m512d;
struct Vec {V x;};
static inline long au(const float* x){long a=0;for(int h=0;h<15;h++)a|=long(x[h])<<h;return a;}
template<int C,int D> void calc(const float *p,const float *y,int n,int k,int b,double *out){
  std::vector<Vec> f(n+1),t(n*(D?D:1));
  V inf=_mm512_set1_pd(INFINITY);
  for(int j=0;j<n;j++){
    for(int l=0;l<8;l++){
      auto z=y+25*(n*std::min(b+l,k-1)+j);
      if constexpr(D==0)t[j].x[l]=au(z);
      else for(int h=0;h<D;h++) t[j*D+h].x[l]=z[C+h];
    }
    f[j+1].x=inf;
  }
  f[0].x=_mm512_setzero_pd();
  std::vector<Vec> edge(n+1);
  edge[0].x=_mm512_setzero_pd();
  for(int i=1;i<=n;i++)edge[i].x=inf;
  constexpr int step=D==8?64:(D==15?32:192);
  for(int col=0;col<n;col+=step){
  V prev=edge[0].x;
  edge[0].x=inf;
  for(int i=0;i<n;i++){
    V diag=prev,left=edge[i+1].x;
    prev=left;
    auto z=p+i*25;
    __m512i mask;
    V pp[D+1];
    if constexpr(D==0)mask=_mm512_set1_epi64(au(z));
    else for(int h=0;h<D;h++)pp[h]=_mm512_set1_pd(z[C+h]);
    for(int j=col;j<std::min(n,col+step);j++){
      V v=_mm512_setzero_pd();
      if constexpr(D==0)v=_mm512_cvtepi64_pd(_mm512_popcnt_epi64(_mm512_xor_si512(mask,_mm512_cvtpd_epi64(t[j].x))));
      else {
        #pragma GCC unroll 16
        for(int h=0;h<D;h++){V diff=pp[h]-t[j*D+h].x; v=v+diff*diff;}
      }
      V up=f[j+1].x;
      left=_mm512_min_pd(left,_mm512_min_pd(diag,up))+v;
      f[j+1].x=left;diag=up;
    }
    edge[i+1].x=left;
  }}
  for(int l=0;l<8 && l+b<k;l++)out[b+l]=sqrt(f[n].x[l]);
}
extern "C" void cpu(const float *p,const float *y,int n,int k,double *r,int packed,int nt,int nq){
  int blocks=(k+7)/8;
  #pragma omp parallel for schedule(dynamic,1) num_threads(nt)
  for(int x=0;x<3*nq*blocks;x++){
    int q=x/blocks%nq,b=(x%blocks)*8,g=x/(nq*blocks);
    auto a=p+q*n*25;auto o=r+(nq*g+q)*k;
    if(g==0)calc<17,8>(a,y,n,k,b,o);
    else if(g==1)calc<15,2>(a,y,n,k,b,o);
    else if(packed)calc<0,0>(a,y,n,k,b,o);
    else calc<0,15>(a,y,n,k,b,o);
  }
}
