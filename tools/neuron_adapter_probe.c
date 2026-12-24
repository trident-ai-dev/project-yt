#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int32_t type; uint32_t dimensionCount; const uint32_t *dimensions; float scale; int32_t zeroPoint; } NeuronOperandType;
typedef int (*fn_model_create)(void **);
typedef int (*fn_model_free)(void *);
typedef int (*fn_model_add_operand)(void *, const NeuronOperandType *);
typedef int (*fn_model_set_operand_value)(void *, uint32_t, const void *, size_t);
typedef int (*fn_model_add_operation)(void *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
typedef int (*fn_model_identify_io)(void *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
typedef int (*fn_model_finish)(void *);
typedef int (*fn_comp_create)(void *, void **);
typedef int (*fn_comp_finish)(void *);
typedef int (*fn_comp_free)(void *);
typedef int (*fn_exec_create)(void *, void **);
typedef int (*fn_exec_free)(void *);
typedef int (*fn_exec_set_io)(void *, uint32_t, const NeuronOperandType *, const void *, size_t);
typedef int (*fn_exec_set_out)(void *, uint32_t, const NeuronOperandType *, void *, size_t);
typedef int (*fn_exec_compute)(void *);

typedef int (*fn_get_device_count)(uint32_t *);
typedef int (*fn_get_device)(uint32_t, void **);
typedef int (*fn_device_name)(void *, const char **);

#define LOAD(n,t) t n=(t)dlsym(h,#n); if(!n){fprintf(stderr,"missing %s\\n",#n); return 2;}

int main(void){
 void *h=dlopen("/system_ext/lib64/libneuronusdk_adapter.mtk.so",RTLD_LAZY|RTLD_LOCAL);
 if(!h){fprintf(stderr,"dlopen: %s\\n",dlerror()); return 1;}
 LOAD(Neuron_getDeviceCount,fn_get_device_count); LOAD(Neuron_getDevice,fn_get_device); LOAD(NeuronDevice_getName,fn_device_name);
 LOAD(NeuronModel_create,fn_model_create); LOAD(NeuronModel_free,fn_model_free); LOAD(NeuronModel_addOperand,fn_model_add_operand);
 LOAD(NeuronModel_setOperandValue,fn_model_set_operand_value); LOAD(NeuronModel_addOperation,fn_model_add_operation);
 LOAD(NeuronModel_identifyInputsAndOutputs,fn_model_identify_io); LOAD(NeuronModel_finish,fn_model_finish);
 LOAD(NeuronCompilation_create,fn_comp_create); LOAD(NeuronCompilation_finish,fn_comp_finish); LOAD(NeuronCompilation_free,fn_comp_free);
 LOAD(NeuronExecution_create,fn_exec_create); LOAD(NeuronExecution_free,fn_exec_free); LOAD(NeuronExecution_setInput,fn_exec_set_io);
 LOAD(NeuronExecution_setOutput,fn_exec_set_out); LOAD(NeuronExecution_compute,fn_exec_compute);
 uint32_t dc=0; int rc=Neuron_getDeviceCount(&dc); printf("device_count=%u rc=%d\\n",dc,rc);
 for(uint32_t i=0;i<dc;i++){void*d=NULL;const char*n=NULL;int a=Neuron_getDevice(i,&d);int b=d?NeuronDevice_getName(d,&n):-1;printf("device[%u]=%s get=%d name=%d\\n",i,n?n:"?",a,b);}
 const uint32_t n=256, dims[1]={n}; NeuronOperandType t={3,1,dims,0.0f,0}; NeuronOperandType scalar={1,0,NULL,0.0f,0};
 void *m=NULL,*c=NULL; rc=NeuronModel_create(&m); printf("model_create=%d\\n",rc); if(rc) return 3;
 for(int i=0;i<4;i++){rc=NeuronModel_addOperand(m,i==2?&scalar:&t); if(rc){printf("add_operand[%d]=%d\\n",i,rc);return 4;}}
 int32_t act=0; rc=NeuronModel_setOperandValue(m,2,&act,sizeof(act)); printf("set_activation=%d\\n",rc);
 uint32_t ins[3]={0,1,2}, outs[1]={3}, io_in[2]={0,1}, io_out[1]={3};
 rc=NeuronModel_addOperation(m,0,3,ins,1,outs); printf("add=%d\\n",rc); rc=NeuronModel_identifyInputsAndOutputs(m,2,io_in,1,io_out); printf("io=%d\\n",rc); rc=NeuronModel_finish(m); printf("model_finish=%d\\n",rc);
 rc=NeuronCompilation_create(m,&c); printf("comp_create=%d\\n",rc); rc=NeuronCompilation_finish(c); printf("comp_finish=%d\\n",rc); if(rc)return 5;
 float a[n],b[n],o[n]; for(int i=0;i<n;i++){a[i]=(float)i;b[i]=(float)(1000-i);o[i]=0;}
 double worst=0; for(int rep=0;rep<6;rep++){
   void *e=NULL; rc=NeuronExecution_create(c,&e); if(rc){printf("exec_create[%d]=%d\\n",rep,rc);return 6;}
   rc=NeuronExecution_setInput(e,0,NULL,a,sizeof(a)); if(rc){printf("setin0=%d\\n",rc);return 7;}
   rc=NeuronExecution_setInput(e,1,NULL,b,sizeof(b)); if(rc){printf("setin1=%d\\n",rc);return 8;}
   rc=NeuronExecution_setOutput(e,0,NULL,o,sizeof(o)); if(rc){printf("setout=%d\\n",rc);return 9;}
   rc=NeuronExecution_compute(e); printf("compute[%d]=%d out0=%.1f\\n",rep,rc,o[0]); if(rc){return 10;}
   for(int i=0;i<n;i++){double err=fabs((double)o[i]-(double)(a[i]+b[i])); if(err>worst)worst=err;}
   NeuronExecution_free(e);
 }
 printf("verify_worst_error=%.3g RESULT=%s\\n",worst,worst<1e-4?"PASS":"FAIL");
 NeuronCompilation_free(c); NeuronModel_free(m); dlclose(h); return worst<1e-4?0:11;
}
