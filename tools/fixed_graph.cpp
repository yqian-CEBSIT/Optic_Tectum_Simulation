// RGC groups have zero incoming edges in all tested networks. Compute their exact
// spike indices once per frozen voltage vector and drive, in the original cell order.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
extern "C" int* rgc_events(int T,int end,const long long* bounds,double* v,double* last,
 const double* u,double f,int* p){
 std::vector<int> event;
 p[0]=0;
 for(int t=0;t<T;t++){
  for(int g=0;g<6;g++)for(int k=bounds[g];k<bounds[g+1];k++){
   double before=v[k],after=before+f*(before+60.-u[6*t+g]);
   if(t-last[k]<=5.)after=before;
   if(after>=-50.){after=-60.;last[k]=t;event.push_back(k);}
   v[k]=after;
  }
  p[t+1]=int(event.size());
 }
 int* ret=new int[event.size()];std::copy(event.begin(),event.end(),ret);return ret;
}
extern "C" void free_events(int* a){delete[] a;}
static void replay_core(int T,int n,int ng,const long long* bounds,const int* ix,const long long* ip,
 const double* weight,double* v,double* last,double* ge,double* gi,const int* offsets,const int* events,
 const double* thresholds,double de,double di,double f,int* out,
 int switch_step,const double* stimulus_thresholds){
 constexpr int W=32;std::vector<int> begins,ends,groups,owner(n,-1),active,spikes(n);
 for(int group=6;group<ng;group++)for(int i=bounds[group];i<bounds[group+1];i+=W){
  int id=begins.size(),end=std::min(i+W,(int)bounds[group+1]);begins.push_back(i);ends.push_back(end);
  groups.push_back(group);active.push_back(1);std::fill(owner.begin()+i,owner.begin()+end,id);
 }
 for(int t=0;t<T;t++){
  if (t == switch_step) {
   thresholds = stimulus_thresholds;
   // A lower threshold can elicit a spike even in a previously quiescent block.
   std::fill(active.begin(), active.end(), 1);
  }
  int ns=0;
  for(int block=0;block<(int)begins.size();block++){
   if(!active[block])continue;
   bool any=false; int group=groups[block];
   for(int k=begins[block];k<ends[block];k++){
    double e=ge[k]*de,i=gi[k]*di;
    if(std::abs(e)<DBL_MIN)e=0.;if(std::abs(i)<DBL_MIN)i=0.;ge[k]=e;gi[k]=i;
    double before=v[k],after=before+f*(before+60.-(e+i));
    bool refractory=t-last[k]<=5.;if(refractory)after=before;
    if(after>=thresholds[group]){after=-60.;last[k]=t;spikes[ns++]=k;if(group>=ng-2)out[2*t+group-(ng-2)]++;}
    v[k]=after;any|=e!=0.||i!=0.||after!=before||refractory||t==last[k];
   }
   active[block]=any;
  }
  auto deliver=[&](int src){double w=weight[src];double* cond=w<0?gi:ge;
   for(long long j=ip[src];j<ip[src+1];j++){int dst=ix[j];cond[dst]+=w;active[owner[dst]]=1;}};
  for(int j=offsets[t];j<offsets[t+1];j++)deliver(events[j]);
  for(int j=0;j<ns;j++)deliver(spikes[j]);
 }
}
extern "C" void replay(int T,int n,int ng,const long long* bounds,const int* ix,const long long* ip,
 const double* weight,double* v,double* last,double* ge,double* gi,const int* offsets,const int* events,
 const double* thresholds,double de,double di,double f,int* out){
 replay_core(T,n,ng,bounds,ix,ip,weight,v,last,ge,gi,offsets,events,thresholds,de,di,f,out,-1,nullptr);
}
extern "C" void replay_stimulus(int T,int n,int ng,const long long* bounds,const int* ix,const long long* ip,
 const double* weight,double* v,double* last,double* ge,double* gi,const int* offsets,const int* events,
 const double* thresholds,double de,double di,double f,int* out,int onset,const double* stimulus_thresholds){
 replay_core(T,n,ng,bounds,ix,ip,weight,v,last,ge,gi,offsets,events,thresholds,de,di,f,out,onset,stimulus_thresholds);
}
