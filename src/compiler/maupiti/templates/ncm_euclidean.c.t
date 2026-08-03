#include "maupiti_nn_kernels.h"
#include <stdint.h>

int32_t protos[${protoArraySize}] = {${protos}};
int16_t sampleCount[${Nclass}] = {${protocount}};
int8_t protoCount = ${Nclass};
int16_t protoSize = ${protoSize};
int64_t acc[${protoSize}] = {0};

int classify(int32_t* BUFFER) {
    // classify an embedding
    uint64_t dist = 0;
    int8_t argmin = 0;
    uint64_t min = 0;
    int8_t firstProtoFound = 0;

    for (int8_t i = 0; i < protoCount; i++) { // compute the argmin among the defined prototypes
        if (sampleCount[i] > 0) {
            dist = 0;
            for (int16_t j = 0; j < protoSize; j++) {
                int32_t diff = protos[i*protoSize + j] - BUFFER[j];
                dist += ((uint64_t) diff) * ((uint64_t) diff);
            }
            if (firstProtoFound == 0) { // The min is set to the first encountered prototype
                firstProtoFound = 1;
                min = dist;
                argmin = i;
            }
            else {
                if (dist < min) { // For other prototypes, we compute the argmin
                    argmin = i;
                    min = dist;
                }
            }
        }
    }
    if (firstProtoFound == 0) {return -1;} // If no prototype is defined, we return -1
    return argmin;
}

int accumulate(int32_t* buffer){
     for (int i=0; i< protoSize; i++) {acc[i] += (int64_t) buffer[i];}
}

int train(int index, int shift) {
    for (int i=0; i < protoSize; i++) {
        protos[index*protoSize + i] = (int32_t) (acc[i] >> shift);
    }
    sampleCount[index] = 1 << shift;
    return 0;
}
    