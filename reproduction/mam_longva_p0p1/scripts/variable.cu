#include <cuda_runtime.h>
#include <math.h>
template<int O,int D> __global__ void dtw(const float* __restrict__ p,const float* __restrict__ t,int n,int m,int r,double* space,double* y){
 const int id=blockIdx.x,group=D;
 const int base=(id*3+group);
 const int lo=group==0?0:group==1?15:17;
 const int hi=group==0?15:group==1?17:25;
 const int stride=m+1;
 double *a=space+(long long)base*3*stride,*b=a+stride,*c=b+stride;
 const float *pred=p+(id/r)*25*n;
 const float *gt=t+(id%r)*25*m;
 if(threadIdx.x==0){a[0]=0;b[0]=INFINITY;b[1]=INFINITY;}
 __syncthreads();
 for(int d=2;d<=n+m;d++){
    int begin=max(1,d-n),end=min(m,d-1);
    if(threadIdx.x==0){
        if(d<=m)c[d]=INFINITY;
        if(d<=n)c[0]=INFINITY;
    }
    for(int j=begin+threadIdx.x;j<=end;j+=blockDim.x){
        double cost=0;
        if(group==0 && O){
            cost=__popc(__float_as_uint(pred[d-j-1]) ^ __float_as_uint(gt[j-1]));
        }else{
            #pragma unroll
            for(int h=lo;h<hi;h++){
                double diff=double(pred[h*n+d-j-1])-double(gt[h*m+j-1]);
                cost=__dadd_rn(cost,__dmul_rn(diff,diff));
            }
        }
        c[j]=cost+fmin(a[j-1],fmin(b[j-1],b[j]));
    }
    __syncthreads();
    double *tmp=a;a=b;b=c;c=tmp;
 }
 if(threadIdx.x==0)y[base]=sqrt(b[m]);
}
extern "C" void run(const float*a,const float*b,int n,int m,int nr,double*edge,double*result,cudaStream_t s,int packed,int nq) {
 int width=m<=400?64:m<1600?128:m<3800?256:512;
 if(packed)dtw<1,0><<<nq*nr,width,0,s>>>(a,b,n,m,nr,edge,result);
 else dtw<0,0><<<nq*nr,width,0,s>>>(a,b,n,m,nr,edge,result);
 dtw<0,1><<<nq*nr,width,0,s>>>(a,b,n,m,nr,edge,result);
 dtw<0,2><<<nq*nr,width,0,s>>>(a,b,n,m,nr,edge,result);
}
