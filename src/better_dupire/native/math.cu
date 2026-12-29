// Shared FP64 primitives. x = K / F; 's' denotes total standard deviation.
#ifdef __CUDACC_RTC__
#define HD __device__ __forceinline__
#else
#define HD inline
#endif
HD double pos(double x){return x>0?x:0;}
HD double N(double x){return 0.5*erfc(-0.70710678118654752440*x);}
HD double pdf(double x){return 0.39894228040143267794*exp(-0.5*x*x);}
HD double black(double m, double x, double s, double cp){
    if(s<=0) return pos(cp*(m-x));
    double d=log(m/x)/s+0.5*s;
    return pos(cp*(m*N(cp*d)-x*N(cp*(d-s))));
}
HD double invert(double x, double y){
    if(!(y>0 && y<fmin(x,1.0))) return -1.;
    double a=0., b=20.;
    for(int h=0;h<52;++h){
        double s=0.5*(a+b);
        if(black(1.,x,s,(x<1.?-1.:1.))>y) b=s;
        else a=s;
    }
    return 0.5*(a+b);
}
// First tenor smile at t/T=u. Returns time value, x^2 density and
// derivative contribution d c / d u from the moving component means.
HD void atom(double x,double u,double h,double a,double p,
             double &c,double &g,double &b){
    if(p<=0) return;
    double r=sqrt(u), m=1+(a-1)*r, s=h*r;
    double d=log(m/x)/s+0.5*s, cp=x<1.?-1.:1.;
    double w=cp*p*N(cp*d);
    c+=m*w-p*cp*x*N(cp*(d-s));
    g+=p*x*pdf(d-s)/s;
    b+=(a-1)*w/(2*r);
}
#ifdef __CUDACC_RTC__
extern "C" __global__ void basis(int n,int m,double h,const double*x,const double*a,double*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*m){double k=x[i/m];out[i]=black(a[i%m],k,h,k<1?-1.:1.);}
}
extern "C" __global__ void implied(int n,const double*x,const double*y,double*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=invert(x[i],y[i]);
}
extern "C" __global__ void field(int n,int m,double h,const double*x,const double*u,
                                  const double*a,const double*p,double*out){
    int i=blockIdx.x, j=threadIdx.x;
    if(i>=n)return;
    double c=0,g=0,b=0;
    for(int k=j;k<m;k+=128)atom(x[i],u[i],h,a[k],p[k],c,g,b);
    __shared__ double sc[128],sg[128],sb[128];
    sc[j]=c;sg[j]=g;sb[j]=b;__syncthreads();
    for(int s=64;s>0;s>>=1){
        if(j<s){sc[j]+=sc[j+s];sg[j]+=sg[j+s];sb[j]+=sb[j+s];}
        __syncthreads();
    }
    if(j==0){out[3*i]=sc[0];out[3*i+1]=sg[0];out[3*i+2]=sb[0];}
}
#endif
