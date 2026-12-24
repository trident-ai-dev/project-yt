#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    void *h = dlopen("/system/lib64/libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        printf("dlopen_error=%s\n", dlerror());
        return 2;
    }
    PFN_vkGetInstanceProcAddr gipa =
        (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
    printf("gipa=%p\n", (void *)gipa);
    if (!gipa) return 3;
    PFN_vkEnumerateInstanceVersion enumVer =
        (PFN_vkEnumerateInstanceVersion)gipa(NULL, "vkEnumerateInstanceVersion");
    uint32_t ver = VK_API_VERSION_1_0;
    if (enumVer) {
        VkResult r = enumVer(&ver);
        printf("instance_version_rc=%d version=%u.%u.%u\n",
               r, VK_VERSION_MAJOR(ver), VK_VERSION_MINOR(ver), VK_VERSION_PATCH(ver));
    }
    PFN_vkCreateInstance createInstance =
        (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    PFN_vkEnumeratePhysicalDevices enumPhys = NULL;
    VkApplicationInfo ai = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ProjectYT",
        .applicationVersion = 1,
        .pEngineName = "ProjectYT",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_1
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &ai
    };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult cr = createInstance(&ci, NULL, &inst);
    printf("create_instance_rc=%d instance=%p\n", cr, (void*)inst);
    if (cr != VK_SUCCESS) {
        dlclose(h);
        return 4;
    }
    enumPhys = (PFN_vkEnumeratePhysicalDevices)
        gipa(inst, "vkEnumeratePhysicalDevices");
    uint32_t n = 0;
    VkResult er = enumPhys(inst, &n, NULL);
    printf("physical_count_rc=%d count=%u\n", er, n);
    if (n) {
        VkPhysicalDevice *ds = calloc(n, sizeof(*ds));
        enumPhys(inst, &n, ds);
        PFN_vkGetPhysicalDeviceProperties getProps =
            (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
        for (uint32_t i=0;i<n;i++) {
            VkPhysicalDeviceProperties p;
            getProps(ds[i], &p);
            printf("GPU[%u] name=%s vendor=0x%x device=0x%x type=%d api=%u.%u.%u driver=%u.%u.%u\n",
                   i, p.deviceName, p.vendorID, p.deviceID, p.deviceType,
                   VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion),
                   VK_VERSION_PATCH(p.apiVersion), VK_VERSION_MAJOR(p.driverVersion),
                   VK_VERSION_MINOR(p.driverVersion), VK_VERSION_PATCH(p.driverVersion));
        }
        free(ds);
    }
    PFN_vkDestroyInstance destroy =
        (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
    destroy(inst, NULL);
    dlclose(h);
    return 0;
}
