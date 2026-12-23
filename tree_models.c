/* Gradient boosting and random forests on inputs with up to 256 bins.
   gb: boosting (1) or forest (0); T: trees; lr: learning rate; mxl: leaves; ml: samples in a leaf; mtry: inputs at a split; ex: random thresholds; bt: bootstrap samples */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef uint8_t u8;
static inline uint64_t rn(uint64_t*s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
typedef struct{int a,b,f,t,l,r; float g,v;} Nd;
static void best(const u8*B,int d,const float*y,const int*ix,Nd*q,int ml,int mtry,int ex,uint64_t*s,int*fp){
  int n=q->b-q->a; q->g=-1; double S=0; for(int i=q->a;i<q->b;i++)S+=y[ix[i]];
  q->v=S/n; if(n<2*ml)return; double par=S*S/n;
  for(int k=0;k<mtry;k++){int j=k+rn(s)%(d-k);int t=fp[k];fp[k]=fp[j];fp[j]=t;}
  for(int k=0;k<mtry;k++){ int f=fp[k]; float hs[256]; int hc[256]; memset(hs,0,sizeof hs); memset(hc,0,sizeof hc); int lo=255,hi=0;
    for(int i=q->a;i<q->b;i++){int b=B[(size_t)ix[i]*d+f];hs[b]+=y[ix[i]];hc[b]++; if(b<lo)lo=b; if(b>hi)hi=b;}
    if(lo==hi)continue; int cut=-1; if(ex) cut=lo+rn(s)%(hi-lo);
    double L=0;int nl=0;
    for(int b=lo;b<hi;b++){L+=hs[b];nl+=hc[b]; if(ex){ if(b!=cut)continue; } else if(!hc[b])continue;
      int nr=n-nl; if(nl<ml||nr<ml)continue; double g=L*L/nl+(S-L)*(S-L)/nr-par; if(g>q->g){q->g=g;q->f=f;q->t=b;}} }
}
void ens(const u8*B,int n,int d,const float*y,int gb,int T,float lr,int mxl,int ml,int mtry,int ex,int bt,uint64_t seed,const u8*E,int ne,float*out){
  uint64_t s=seed*2654435761ULL+88172645463325252ULL; for(int i=0;i<8;i++)rn(&s);
  int cap=2*n+4; Nd*N=malloc(cap*sizeof(Nd)); int*ix=malloc(n*4),*tm=malloc(n*4),*fp=malloc(d*4),*lv=malloc(cap*4); float*r=malloc(n*4);
  double m=0; for(int i=0;i<n;i++)m+=y[i]; m/=n; float b0=gb?m:0; for(int i=0;i<n;i++)r[i]=y[i]-b0; for(int i=0;i<ne;i++)out[i]=b0; for(int j=0;j<d;j++)fp[j]=j;
  for(int t=0;t<T;t++){ for(int i=0;i<n;i++)ix[i]=bt?(int)(rn(&s)%n):i; int c=1,L=1; N[0].a=0;N[0].b=n;N[0].l=-1; best(B,d,r,ix,&N[0],ml,mtry,ex,&s,fp); lv[0]=0;
    if(mxl>=n){ /* trees without a limit on the number of leaves */
      for(int w=0;w<L;){ Nd*q=&N[lv[w]]; if(q->g<=1e-9){w++;continue;} int p=q->a,z=0; for(int i=q->a;i<q->b;i++){ if(B[(size_t)ix[i]*d+q->f]<=q->t)ix[p++]=ix[i]; else tm[z++]=ix[i];} memcpy(ix+p,tm,z*4);
        N[c].a=q->a;N[c].b=p;N[c].l=-1;N[c+1].a=p;N[c+1].b=q->b;N[c+1].l=-1; best(B,d,r,ix,&N[c],ml,mtry,ex,&s,fp); best(B,d,r,ix,&N[c+1],ml,mtry,ex,&s,fp); q->l=c;q->r=c+1; lv[w]=c;lv[L++]=c+1; c+=2; }
    } else while(L<mxl){ int w=-1; float g=1e-9; for(int k=0;k<L;k++) if(N[lv[k]].g>g){g=N[lv[k]].g;w=k;} if(w<0)break; Nd*q=&N[lv[w]]; int p=q->a,z=0; for(int i=q->a;i<q->b;i++){ if(B[(size_t)ix[i]*d+q->f]<=q->t)ix[p++]=ix[i]; else tm[z++]=ix[i];} memcpy(ix+p,tm,z*4);
      N[c].a=q->a;N[c].b=p;N[c].l=-1;N[c+1].a=p;N[c+1].b=q->b;N[c+1].l=-1; best(B,d,r,ix,&N[c],ml,mtry,ex,&s,fp); best(B,d,r,ix,&N[c+1],ml,mtry,ex,&s,fp); q->l=c;q->r=c+1; lv[w]=c;lv[L++]=c+1; c+=2; }
    float a=gb?lr:1.f/T; for(int i=0;i<ne;i++){int k=0; while(N[k].l>=0)k=E[(size_t)i*d+N[k].f]<=N[k].t?N[k].l:N[k].r; out[i]+=a*N[k].v;}
    if(gb&&!bt) for(int k=0;k<L;k++) for(int i=N[lv[k]].a;i<N[lv[k]].b;i++) r[ix[i]]-=lr*N[lv[k]].v; }
  free(N);free(ix);free(tm);free(fp);free(lv);free(r);}
