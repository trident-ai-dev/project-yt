#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define V(name) PFN_vk##name name=(PFN_vk##name)dlsym(h,"vk" #name); if(!name){fprintf(stderr,"missing %s\\n",#name);return 2;}
int main(void){
 void*h=dlopen("/system/lib64/libvulkan.so",RTLD_NOW|RTLD_LOCAL); if(!h){puts("dlopen fail");return 1;}
 V(GetInstanceProcAddr); V(CreateInstance);
 VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,0,"smoke",1,"smoke",1,VK_API_VERSION_1_1};
 VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,0,0,&ai,0,0,0,0}; VkInstance ins=0; VkResult r=CreateInstance(&ici,0,&ins); printf("instance=%d\\n",r); if(r)return 3;
 #define I(name) PFN_vk##name name=(PFN_vk##name)GetInstanceProcAddr(ins,"vk" #name); if(!name){fprintf(stderr,"missingI %s\\n",#name);return 4;}
 I(GetPhysicalDeviceFeatures2); I(EnumeratePhysicalDevices); I(GetPhysicalDeviceQueueFamilyProperties); I(GetPhysicalDeviceFeatures); I(GetPhysicalDeviceProperties); I(CreateDevice); I(DestroyInstance);
 uint32_t n=0; EnumeratePhysicalDevices(ins,&n,0); VkPhysicalDevice devs[4]={0}; EnumeratePhysicalDevices(ins,&n,devs); printf("phys=%u\\n",n); if(!n)return 5;
 VkPhysicalDevice pd=devs[0]; VkPhysicalDeviceTimelineSemaphoreFeatures tf={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,0,0}; VkPhysicalDeviceFeatures2 f2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&tf,{0}}; GetPhysicalDeviceFeatures2(pd,&f2); printf("timeline=%d\\n",tf.timelineSemaphore); if(!tf.timelineSemaphore)return 6;
 uint32_t qn=0; GetPhysicalDeviceQueueFamilyProperties(pd,&qn,0); VkQueueFamilyProperties qp[8]; GetPhysicalDeviceQueueFamilyProperties(pd,&qn,qp); uint32_t qi=0; while(qi<qn && !(qp[qi].queueFlags&VK_QUEUE_COMPUTE_BIT))qi++; float pr=1.0f; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,qi,1,&pr}; tf.timelineSemaphore=VK_TRUE; VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&tf,0,1,&qci,0,0,0,0,0}; VkDevice dev=0; r=CreateDevice(pd,&dci,0,&dev); printf("device=%d qi=%u\\n",r,qi); if(r)return 7;
 #define D(name) PFN_vk##name name=(PFN_vk##name)dlsym(dlopen("/system/lib64/libvulkan.so",RTLD_NOW),"vk" #name); if(!name){name=(PFN_vk##name)GetInstanceProcAddr(ins,"vk" #name);} if(!name){fprintf(stderr,"missingD %s\\n",#name);return 8;}
 D(GetDeviceQueue2); D(CreateCommandPool); D(AllocateCommandBuffers); D(BeginCommandBuffer); D(EndCommandBuffer); D(CreateSemaphore); D(QueueSubmit); D(DeviceWaitIdle); D(DestroySemaphore); D(DestroyCommandPool); D(DestroyDevice);
 VkQueue q=0; VkDeviceQueueInfo2 qi2={VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,0,0,qi,0}; GetDeviceQueue2(dev,&qi2,&q); VkCommandPool pool=0; VkCommandPoolCreateInfo pci={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,0,VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,qi}; r=CreateCommandPool(dev,&pci,0,&pool); printf("pool=%d\\n",r); VkCommandBuffer cb=0; VkCommandBufferAllocateInfo cai={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,pool,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1,&cb}; r=AllocateCommandBuffers(dev,&cai,&cb); printf("alloc=%d\\n",r); VkCommandBufferBeginInfo bi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; r=BeginCommandBuffer(cb,&bi); printf("begin=%d\\n",r); r=EndCommandBuffer(cb); printf("end=%d\\n",r);
 VkSemaphoreTypeCreateInfo st={VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,0,VK_SEMAPHORE_TYPE_TIMELINE,0}; VkSemaphoreCreateInfo sci={VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,&st,0}; VkSemaphore sem=0; r=CreateSemaphore(dev,&sci,0,&sem); printf("sem=%d\\n",r); uint64_t sig=1; VkTimelineSemaphoreSubmitInfo tsi={VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,0,0,0,1,&sig}; VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO,&tsi,0,0,0,1,&cb,1,&sem}; r=QueueSubmit(q,1,&si,0); printf("timeline_submit=%d\\n",r); r=DeviceWaitIdle(dev); printf("wait=%d RESULT=%s\\n",r,r==VK_SUCCESS?"PASS":"FAIL"); DestroySemaphore(dev,sem,0); DestroyCommandPool(dev,pool,0); DestroyDevice(dev,0); DestroyInstance(ins,0); return r==VK_SUCCESS?0:9;
}
