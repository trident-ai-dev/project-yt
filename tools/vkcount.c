#include <stdio.h>
extern int ggml_backend_vk_get_device_count(void);
int main(void){int n=ggml_backend_vk_get_device_count(); printf("COUNT=%d\n",n); return 0;}
