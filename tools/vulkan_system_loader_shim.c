#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>

static void *(*real_dlopen)(const char *, int) = 0;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void init_real(void) {
    real_dlopen = (void *(*)(const char *, int))dlsym(RTLD_NEXT, "dlopen");
}

void *dlopen(const char *filename, int flags) {
    pthread_once(&once, init_real);
    if (real_dlopen && filename &&
        (!strcmp(filename, "libvulkan.so") ||
         !strcmp(filename, "libvulkan.so.1"))) {
        return real_dlopen("/system/lib64/libvulkan.so", flags);
    }
    return real_dlopen ? real_dlopen(filename, flags) : 0;
}
