// All-pairs distances by repeated unions of closed neighborhoods.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
using U=uint64_t;
extern "C" int metrics(int n, const int *p,const int *j, double *out) {
 const int w=((n+63)/64+3)/4*4;
 std::vector<U> a(w*n),b(w*n);
 for(int u=0;u<n;u++){
   for(int k=p[u];k<p[u+1];k++)a[u*w+j[k]/64]|=U(1)<<(j[k]%64);
 }
 // Triangle counts (for the simple undirected projection).
 double c=0;
 for(int u=0;u<n;u++){
    int d=p[u+1]-p[u],count=0;if(d<2)continue;
    for(int k=p[u];k<p[u+1];k++) {
      int v=j[k];
      for(int l=0;l<w;l++) count+=__builtin_popcountll(a[u*w+l]&a[v*w+l]);
    }
    c+=double(count)/(d*(d-1));
 }
 out[0]=c/n;
 for(int u=0;u<n;u++)a[u*w+u/64]|=U(1)<<(u%64);
 long long cnt=p[n],dist=cnt; int dia=1;
 std::vector<int>changed(n,1),next(n);
 for(int r=2;r<=n;r++){
    long long gain=0;
    for(int u=0;u<n;u++){
       auto base=&a[u*w],buf=&b[u*w];
       std::memcpy(buf,base,w*sizeof(U));
       for(int k=p[u];k<p[u+1];k++){
          int v=j[k]; if(!changed[v])continue;
          auto other=&a[v*w];for(int l=0;l<w;l++)buf[l]|=other[l];
       }
       int z=0;
       for(int l=0;l<w;l++)z+=__builtin_popcountll(buf[l]^base[l]);
       gain+=z;next[u]=(z>0);
    }
    if(!gain)break;
    dia=r;dist+=gain*r;cnt+=gain;
    std::swap(a,b); std::swap(changed,next);
    if(cnt==1LL*n*(n-1))break;
 }
 out[1]=double(dist)/cnt;out[2]=double(cnt)/(1LL*n*(n-1));out[3]=dia;
 return 0;
}
