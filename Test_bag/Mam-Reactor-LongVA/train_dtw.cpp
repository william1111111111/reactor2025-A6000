#include <cmath>
#include <limits>
#include <vector>
#include <algorithm>
template<int lo, int hi>
double group(const float *x,const float *y,float *g,int n,double w){
    std::vector<unsigned char> path(n*n);
    std::vector<double> z(n+1,std::numeric_limits<double>::infinity());
    z[0]=0;
    for(int i=0;i<n;++i){
        double diag=z[0];
        z[0]=std::numeric_limits<double>::infinity();
        for(int j=0;j<n;++j){
            double up=z[j+1],left=z[j],v=0;
            for(int a=lo;a<hi;a++){
                double d=double(x[i*25+a])-y[j*25+a];v+=d*d;
            }
            double best=std::min(diag,std::min(up,left));
            path[i*n+j]=best==diag?0:(best==up?1:2);
            z[j+1]=best+v;
            diag=up;
        }
    }
    double dist=std::sqrt(z[n]);
    if(dist==0)return 0;
    for(int i=n-1,j=n-1;i>=0 && j>=0;){
        for(int a=lo;a<hi;a++)g[i*25+a]+=w*(x[i*25+a]-y[j*25+a])/dist;
        int dir=path[i*n+j];
        i-=dir!=2;j-=dir!=1;
    }
    return w*dist;
}
extern "C" void paired(const float *x,const float *y,float *g,float *cost,int count,int n,int q){
    #pragma omp parallel for num_threads(12) schedule(static)
    for(int k=0;k<count;k++){
        auto a=x+k*n*25,b=y+(k/q)*n*25;
        auto grad=g+k*n*25;
        cost[k]=group<0,15>(a,b,grad,n,1./15)+group<15,17>(a,b,grad,n,1.)+group<17,25>(a,b,grad,n,1./8);
    }
}
