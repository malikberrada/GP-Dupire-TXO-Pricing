#include <math.h>
#include <stdlib.h>
#include "math.cu"
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API void basis(int n,int m,double h,const double*x,const double*a,double*out){
    for(int i=0;i<n;++i) for(int j=0;j<m;++j)
        out[i*m+j]=black(a[j],x[i],h,x[i]<1?-1.:1.);
}
API void implied(int n,const double*x,const double*y,double*out){
    for(int i=0;i<n;++i)out[i]=invert(x[i],y[i]);
}
API void field(int n,int m,double h,const double*x,const double*u,const double*a,const double*p,double*out){
    for(int i=0;i<n;++i){
        double c=0,g=0,b=0;
        for(int j=0;j<m;++j)atom(x[i],u[i],h,a[j],p[j],c,g,b);
        out[3*i]=c;out[3*i+1]=g;out[3*i+2]=b;
    }
}
// Forward Dupire solver in normalized strike. Each row of r stores
// 0.5*dt*x^2*variance/dx^2 for the interior. Two Euler starts, then CN.
API int propagate(int n,int steps,const double*r,double*y){
    double *work=(double*)malloc(2*n*sizeof(double));
    if(!work)return 1;
    double *u=work,*v=work+n;
    for(int t=0;t<steps;++t){
        const double th=(t<2)?1.:.5;
        v[0]=y[0];u[0]=0.;
        for(int i=1;i<n-1;++i){
            const double a=r[t*(n-2)+i-1], b=th*a;
            double rhs=y[i]+(1-th)*a*(y[i-1]-2*y[i]+y[i+1]);
            const double den=1+2*b-b*u[i-1];
            u[i]=b/den;v[i]=(rhs+b*v[i-1])/den;
        }
        for(int i=n-2;i>=1;--i)y[i]=v[i]+u[i]*y[i+1];
    }
    free(work);
    return 0;
}
