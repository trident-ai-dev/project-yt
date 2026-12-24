#define __ANDROID_API__ 34
#include <android/NeuralNetworks.h>
#include <android/NeuralNetworksTypes.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(void) {
    uint32_t count = 0;
    int rc = ANeuralNetworks_getDeviceCount(&count);
    printf("device_count rc=%d count=%u\n", rc, count);
    for (uint32_t i = 0; i < count; ++i) {
        ANeuralNetworksDevice *dev = NULL;
        const char *name = NULL, *version = NULL;
        ANeuralNetworks_getDevice(i, &dev);
        ANeuralNetworksDevice_getName(dev, &name);
        ANeuralNetworksDevice_getVersion(dev, &version);
        printf("device[%u] name=%s version=%s\n", i,
               name ? name : "?", version ? version : "?");
    }

    uint32_t n = 4096;
    uint32_t dims[1] = { n };
    ANeuralNetworksOperandType t = {
        ANEURALNETWORKS_TENSOR_FLOAT32, 1, dims, 0.0f, 0
    };
    ANeuralNetworksOperandType scalar = {
        ANEURALNETWORKS_INT32, 0, NULL, 0.0f, 0
    };
    ANeuralNetworksModel *model = NULL;
    rc = ANeuralNetworksModel_create(&model);
    printf("model_create=%d\n", rc);
    if (rc) return 2;
    rc |= ANeuralNetworksModel_addOperand(model, &t);
    rc |= ANeuralNetworksModel_addOperand(model, &t);
    rc |= ANeuralNetworksModel_addOperand(model, &scalar);
    rc |= ANeuralNetworksModel_addOperand(model, &t);
    printf("add_operands=%d\n", rc);

    int32_t none = ANEURALNETWORKS_FUSED_NONE;
    rc = ANeuralNetworksModel_setOperandValue(
        model, 2, &none, sizeof(none));
    printf("set_activation=%d\n", rc);

    uint32_t ins[3] = {0, 1, 2};
    uint32_t outs[1] = {3};
    rc = ANeuralNetworksModel_addOperation(
        model, ANEURALNETWORKS_ADD, 3, ins, 1, outs);
    printf("add_operation=%d\n", rc);

    uint32_t mi[2] = {0, 1};
    uint32_t mo[1] = {3};
    rc = ANeuralNetworksModel_identifyInputsAndOutputs(
        model, 2, mi, 1, mo);
    printf("identify_io=%d\n", rc);

    rc = ANeuralNetworksModel_finish(model);
    printf("model_finish=%d\n", rc);

    ANeuralNetworksCompilation *comp = NULL;
    rc = ANeuralNetworksCompilation_create(model, &comp);
    printf("compile=%d\n", rc);
    ANeuralNetworksExecution *exe = NULL;
    rc = ANeuralNetworksExecution_create(comp, &exe);
    printf("execution_create=%d\n", rc);
    if (rc) {
        ANeuralNetworksCompilation_free(comp);
        ANeuralNetworksModel_free(model);
        return 3;
    }

    float a[4096], b[4096], out[4096];
    for (uint32_t i = 0; i < n; ++i) {
        a[i] = (float)(i % 101);
        b[i] = (float)((i * 3) % 97);
    }

    rc = ANeuralNetworksExecution_setInput(
        exe, 0, NULL, a, sizeof(a));
    printf("set_input0=%d\n", rc);
    rc = ANeuralNetworksExecution_setInput(
        exe, 1, NULL, b, sizeof(b));
    printf("set_input1=%d\n", rc);
    rc = ANeuralNetworksExecution_setOutput(
        exe, 0, NULL, out, sizeof(out));
    printf("set_output=%d\n", rc);
    double t0 = now_s();
    rc = ANeuralNetworksExecution_compute(exe);
    double dt = now_s() - t0;
    printf("compute=%d time_ms=%.3f verify_err=%.6f\n",
           rc, dt * 1000.0, fabs(out[123] - (a[123] + b[123])));

    ANeuralNetworksExecution_free(exe);
    ANeuralNetworksCompilation_free(comp);
    ANeuralNetworksModel_free(model);
    return rc ? 4 : 0;
}
