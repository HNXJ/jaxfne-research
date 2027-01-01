// Step loop of stream.py, after ../../jdna-learning-scale/surrogate.c: same cells, delay ring, hashes and byte steps. dt 0.1 ms.
// Four rules for plastic synapses; a spike "passes" if the cell's own trace is >= gate. u_x = min(x, 1).
//  0 pair:   source spike  -am*255*x_target;            target spike  +ap*255*x_source
//  1 target: target spike that passes  +ap*255*u_source - h*W
//  2 source: source spike that passes  -h*W;            target spike that passes  +ap*255*u_source
//  3 once:   as 2, but after a passing spike a cell does not pass again for `pause` steps, so a burst counts once
// Traces are read before the spikes of the current step are added.
#include <math.h>
#include <stdint.h>
#include <string.h>
static inline uint32_t mix(uint32_t x){x^=x>>16;x*=0x7FEB352Du;x^=x>>15;x*=0x846CA68Bu;x^=x>>16;return x;}
static inline uint8_t bstep(uint8_t c,float d,uint32_t syn,uint32_t salt){
 float u=(float)(mix(syn^salt)>>8)*0x1p-24f, v=(float)c+floorf(d+u); return v<0?0:v>255?255:(uint8_t)v;}
// code[k]: bit g drives the E cells of group g during tick k (5 ms). counts: [tick, 16], E cells of 8 groups, then PV cells.
// log: up to cap pairs (step, cell) of every spike, *nlog counts all of them.
void run(int N,int L,int ticks,const int*code,int rule,const float*drive,const float*par,const float*base,const int*grp,const int*bin,
 const int*o0,const int*opost,const int*orec,const int*odelay,const int*oval,const int*oplas,const uint32_t*osyn,const uint32_t*owkey,
 const int*i0,const int*ie,const int*ipre,float de,float dx,float ap,float am,float h,float gate,int pause,int*last,
 float*V,float*w,int*ref,float*ge,float*gi,float*x,int*ring,int*t0,uint8_t*W,int*counts,int*log,int64_t cap,int64_t*nlog){
 const float*D=par,*a=par+N,*b=par+2*N; int spk[N]; float I0[N]; uint8_t s[N]; int t=*t0; const float S=0x1p-16f;
 for(int k=0;k<ticks;k++){
  for(int i=0;i<N;i++) I0[i]=base[i]+((grp[i]>=0&&((code[k]>>grp[i])&1))?drive[grp[i]]:0.f);
  for(int q=0;q<50;q++,t++){
   int*re=ring+(size_t)(t%L)*2*N,*ri=re+N;
   for(int i=0;i<N;i++){ge[i]=ge[i]*de+(float)re[i]*S; gi[i]=gi[i]*de+(float)ri[i]*S;}
   memset(re,0,2*N*sizeof(int));
   for(int i=0;i<N;i++){
    float I=ge[i]*(0.f-V[i])+gi[i]*(-80.f-V[i])+I0[i];
    float ar=(V[i]+50.f)/D[i]; ar=ar>20.f?20.f:ar;
    float vc=V[i]+(10.f*(-65.f-V[i])+10.f*D[i]*expf(ar)-w[i]+I)/200.f*0.1f;
    float wa=w[i]+(a[i]*(V[i]+65.f)-w[i])/500.f*0.1f, wr=w[i]-w[i]/500.f*0.1f;
    int act=ref[i]<=0, sp=act&(vc>=-50.f+5.f*D[i]);
    V[i]=(act&&!sp)?vc:-65.f; w[i]=act?(sp?wa+b[i]:wa):wr; ref[i]=sp?50:(ref[i]>0?ref[i]-1:0); s[i]=sp;
   }
   int n=0; for(int i=0;i<N;i++) if(s[i]) spk[n++]=i;
   for(int i=0;i<N;i++) x[i]*=dx;
   for(int j=0;j<n;j++){int p=spk[j]; counts[k*16+bin[p]]++;
    if(*nlog<cap){log[2**nlog]=t; log[2**nlog+1]=p;} ++*nlog;
    int pass=x[p]>=gate&&(rule!=3||t-last[p]>=pause);
    for(int e=o0[p];e<o0[p+1];e++){int f=oplas[e]; int u=f>=0?W[f]*oval[e]:oval[e];
     ring[(size_t)((t+odelay[e])%L)*2*N+orec[e]*N+opost[e]]+=u;
     if(f>=0&&rule==0) W[f]=bstep(W[f],-am*255.f*x[opost[e]],osyn[e],mix((uint32_t)t*2u+owkey[e]));
     if(f>=0&&rule>=2&&pass) W[f]=bstep(W[f],-h*W[f],osyn[e],mix((uint32_t)t*2u+owkey[e]));}}
   if(rule>=0) for(int j=0;j<n;j++){int p=spk[j]; if(rule>0&&(x[p]<gate||(rule==3&&t-last[p]<pause))) continue; last[p]=t;
    for(int e=i0[p];e<i0[p+1];e++){int g=ie[e],f=oplas[g]; float r=x[ipre[e]]; if(rule>0&&r>1.f) r=1.f;
     float d=ap*255.f*r; if(rule==1) d-=h*W[f];
     W[f]=bstep(W[f],d,osyn[g],mix((uint32_t)t*2u+1u+owkey[g]));}}
   for(int j=0;j<n;j++) x[spk[j]]+=1.f;
  }}
 *t0=t;}
