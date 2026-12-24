#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GP(H,I,N) ((PFN_##N)dlsym((H),(I)))

int main(void) {
    void *h = dlopen("/system/lib64/libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("dlopen=%s\n", dlerror()); return 2; }
    PFN_vkGetInstanceProcAddr g = (PFN_vkGetInstanceProcAddr)dlsym(h,"vkGetInstanceProcAddr");
    PFN_vkCreateInstance ci_fn = (PFN_vkCreateInstance)g(NULL,"vkCreateInstance");
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "YTQueueSmoke", 1, "YT", 1, VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ci = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai, 0, NULL, 0, NULL };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = ci_fn(&ci,NULL,&inst);
    printf("create_instance=%d\n",r);
    if (r) return 3;

    PFN_vkEnumeratePhysicalDevices en = (PFN_vkEnumeratePhysicalDevices)g(inst,"vkEnumeratePhysicalDevices");
    uint32_t n=0; r=en(inst,&n,NULL); printf("enum=%d count=%u\n",r,n);
    if (!n) return 4;
    VkPhysicalDevice *phys=calloc(n,sizeof(*phys)); en(inst,&n,phys);
    VkPhysicalDevice pd=phys[0];
    PFN_vkGetPhysicalDeviceProperties gp=(PFN_vkGetPhysicalDeviceProperties)g(inst,"vkGetPhysicalDeviceProperties");
    VkPhysicalDeviceProperties props; memset(&props,0,sizeof(props)); gp(pd,&props);
    printf("device=%s api=%u.%u.%u\n",props.deviceName,VK_VERSION_MAJOR(props.apiVersion),VK_VERSION_MINOR(props.apiVersion),VK_VERSION_PATCH(props.apiVersion));

    PFN_vkGetPhysicalDeviceQueueFamilyProperties qf=(PFN_vkGetPhysicalDeviceQueueFamilyProperties)g(inst,"vkGetPhysicalDeviceQueueFamilyProperties");
    uint32_t qn=0; qf(pd,&qn,NULL); VkQueueFamilyProperties *qp=calloc(qn,sizeof(*qp)); qf(pd,&qn,qp);
    uint32_t family=UINT32_MAX; for(uint32_t i=0;i<qn;i++) if(qp[i].queueCount && (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT)){family=i;break;}
    printf("queue_family=%u queue_count=%u flags=0x%x\n",family, family<qn?qp[family].queueCount:0, family<qn?qp[family].queueFlags:0);
    if(family==UINT32_MAX) return 5;

    float pr=1.0f;
    VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,family,1,&pr};
    VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,0,0,1,&qci,0,NULL,0,NULL,NULL};
    PFN_vkCreateDevice cd=(PFN_vkCreateDevice)g(inst,"vkCreateDevice");
    VkDevice dev=VK_NULL_HANDLE; r=cd(pd,&dci,NULL,&dev); printf("create_device=%d\n",r);
    if(r) return 6;    PFN_vkGetDeviceQueue gdq=(PFN_vkGetDeviceQueue)g(inst,"vkGetDeviceQueue");
    VkQueue q=VK_NULL_HANDLE; gdq(dev,family,0,&q); printf("queue=%p\n",(void*)q);
    PFN_vkCreateCommandPool cpool=(PFN_vkCreateCommandPool)g(inst,"vkCreateCommandPool");
    VkCommandPool pool=VK_NULL_HANDLE; VkCommandPoolCreateInfo pci={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,0,0,family};
    r=cpool(dev,&pci,NULL,&pool); printf("create_pool=%d\n",r); if(r) return 7;

    PFN_vkAllocateCommandBuffers acb=(PFN_vkAllocateCommandBuffers)g(inst,"vkAllocateCommandBuffers");
    VkCommandBuffer cmd=VK_NULL_HANDLE; VkCommandBufferAllocateInfo cai={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,pool,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1};
    r=acb(dev,&cai,&cmd); printf("alloc_cmd=%d\n",r); if(r) return 8;
    PFN_vkBeginCommandBuffer begin=(PFN_vkBeginCommandBuffer)g(inst,"vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer end=(PFN_vkEndCommandBuffer)g(inst,"vkEndCommandBuffer");
    VkCommandBufferBeginInfo bi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,0,VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,NULL};
    r=begin(cmd,&bi); printf("begin=%d\n",r); if(r) return 9;
    r=end(cmd); printf("end=%d\n",r); if(r) return 10;    PFN_vkQueueSubmit submit=(PFN_vkQueueSubmit)g(inst,"vkQueueSubmit");
    VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO,0,0,NULL,NULL,1,&cmd,0,NULL};
    r=submit(q,1,&si,VK_NULL_HANDLE); printf("queue_submit=%d\n",r);
    PFN_vkQueueWaitIdle wait=(PFN_vkQueueWaitIdle)g(inst,"vkQueueWaitIdle");
    if(!r) { r=wait(q); printf("queue_wait_idle=%d\n",r); }
    PFN_vkDeviceWaitIdle dw=(PFN_vkDeviceWaitIdle)g(inst,"vkDeviceWaitIdle"); if(dw) dw(dev);
    PFN_vkDestroyCommandPool xp=(PFN_vkDestroyCommandPool)g(inst,"vkDestroyCommandPool"); if(xp) xp(dev,pool,NULL);
    PFN_vkDestroyDevice xd=(PFN_vkDestroyDevice)g(inst,"vkDestroyDevice"); if(xd) xd(dev,NULL);
    PFN_vkDestroyInstance xi=(PFN_vkDestroyInstance)g(inst,"vkDestroyInstance"); if(xi) xi(inst,NULL);
    free(qp); free(phys); dlclose(h); return r ? 11 : 0;
}
