/* Multilayer perceptron with two hidden layers, sigmoid linear units, AdamW, and a cosine schedule */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static inline uint64_t rn(uint64_t*s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static double un(uint64_t*s){return (rn(s)>>11)*1.1102230246251565e-16;}
static double gs(uint64_t*s){return sqrt(-2*log(un(s)+1e-300))*cos(6.283185307179586*un(s));}
static inline float act(float z,float*dz){float e=1.f/(1.f+expf(-z)); *dz=e+z*e*(1-e); return z*e;}
/* parameters: W1 (H x d), b1, W2 (H x H), b2, w3 (H), b3 */
void mlp(const float*X,int n,int d,const float*y,int H,int epochs,int bs,float lr,float wd,uint64_t seed,const float*E,int ne,float*out){
  uint64_t s=seed*2654435761ULL+88172645463325252ULL; for(int i=0;i<8;i++)rn(&s);
  int P=H*d+H+H*H+H+H+1; float*p=calloc(P,4),*g=calloc(P,4),*m=calloc(P,4),*v=calloc(P,4);
  float*W1=p,*b1=W1+H*d,*W2=b1+H,*b2=W2+H*H,*w3=b2+H,*b3=w3+H; float*gW1=g,*gb1=gW1+H*d,*gW2=gb1+H,*gb2=gW2+H*H,*gw3=gb2+H,*gb3=gw3+H;
  for(int i=0;i<H*d;i++)W1[i]=gs(&s)/sqrt(d); for(int i=0;i<H*H;i++)W2[i]=gs(&s)/sqrt(H); for(int i=0;i<H;i++)w3[i]=gs(&s)/sqrt(H)*0.3;
  int*ix=malloc(n*4); for(int i=0;i<n;i++)ix[i]=i; float h1[256],d1[256],h2[256],d2[256],e1[256],e2[256]; long it=0,tot=(long)epochs*((n+bs-1)/bs);
  for(int ep=0;ep<epochs;ep++){ for(int i=n-1;i>0;i--){int j=rn(&s)%(i+1);int t=ix[i];ix[i]=ix[j];ix[j]=t;}
    for(int a=0;a<n;a+=bs){ int b=a+bs<n?a+bs:n; memset(g,0,P*4);
      for(int q=a;q<b;q++){ const float*x=X+(size_t)ix[q]*d;
        for(int i=0;i<H;i++){float z=b1[i]; const float*w=W1+i*d; for(int k=0;k<d;k++)z+=w[k]*x[k]; h1[i]=act(z,&d1[i]);}
        float o=b3[0]; for(int i=0;i<H;i++){float z=b2[i]; const float*w=W2+i*H; for(int k=0;k<H;k++)z+=w[k]*h1[k]; h2[i]=act(z,&d2[i]); o+=w3[i]*h2[i];}
        float r=(o-y[ix[q]])/(b-a); gb3[0]+=r; memset(e1,0,H*4);
        for(int i=0;i<H;i++){gw3[i]+=r*h2[i]; e2[i]=r*w3[i]*d2[i]; gb2[i]+=e2[i]; float*w=gW2+i*H; const float*u=W2+i*H; float c=e2[i]; for(int k=0;k<H;k++){w[k]+=c*h1[k]; e1[k]+=c*u[k];}}
        for(int i=0;i<H;i++){float c=e1[i]*d1[i]; gb1[i]+=c; float*w=gW1+i*d; for(int k=0;k<d;k++)w[k]+=c*x[k];} }
      it++; float l=lr*0.5f*(1+cosf(3.14159265f*it/tot)); float c1=1-powf(0.9f,it),c2=1-powf(0.999f,it);
      for(int i=0;i<P;i++){m[i]=0.9f*m[i]+0.1f*g[i]; v[i]=0.999f*v[i]+0.001f*g[i]*g[i]; p[i]-=l*((m[i]/c1)/(sqrtf(v[i]/c2)+1e-8f)+wd*p[i]);} } }
  for(int q=0;q<ne;q++){ const float*x=E+(size_t)q*d; float dd;
    for(int i=0;i<H;i++){float z=b1[i]; const float*w=W1+i*d; for(int k=0;k<d;k++)z+=w[k]*x[k]; h1[i]=act(z,&dd);}
    float o=b3[0]; for(int i=0;i<H;i++){float z=b2[i]; const float*w=W2+i*H; for(int k=0;k<H;k++)z+=w[k]*h1[k]; o+=w3[i]*act(z,&dd);} out[q]=o; }
  free(p);free(g);free(m);free(v);free(ix);}
