#include "maupiti_nn_kernels.h"
#include <stdint.h>

int32_t protos[${protoArraySize}] = {${protos}};
int16_t sampleCount[${Nclass}] = {${protocount}};
int32_t norms[${Nclass}] = {${norms}};
int8_t protoCount = ${Nclass};
int16_t protoSize = ${protoSize};
int64_t acc[${protoSize}] = {0};

int classify(int32_t* BUFFER) {
    // classify an embedding
    uint64_t dist = 0;
    int8_t argmax = 0;
    uint64_t max = 0;

    for (int8_t i = 0; i < protoCount; i++) { // compute the argmax among the defined prototypes
        if (sampleCount[i] > 0) {
            dist = 0;

            for (int16_t j = 0; j < protoSize; j++) {
                dist += protos[i*protoSize + j]*BUFFER[j];
            }

            dist = (dist << 17) / norms[i];
                if (dist > max) {
                    argmax = i;
                    max = dist;
                }
        }
    }
    return argmax;
}

int accumulate(int32_t* buffer){
     for (int i=0; i< protoSize; i++) {acc[i] += (int64_t) buffer[i];}
}

uint32_t sqrt64(uint64_t value) {
    if (value < 3) return 1;

    uint32_t b = 0;
    
    uint32_t a = 1 << 10;

    for(int i = 0; i < 70; i++) {
        b = value / a; a = (a+b) /2;
        if(a==b) {return a;}
    }
    return a;
}

uint32_t norm(int32_t prototypes[], int index) {
    uint64_t square = 0;
    for(uint16_t i=0;i<protoSize;i++) {
        square += (uint64_t) (((int64_t) prototypes[index*protoSize + i]) * ((int64_t) prototypes[index*protoSize + i]));
    }
    return sqrt64(square);
}

int train(int index, int shift) {
    for (int i=0; i < protoSize; i++) {
        protos[index*protoSize + i] = (int32_t) (acc[i] >> shift);
    }
    sampleCount[index] = 1 << shift;

    norms[index] = norm(protos, index);
    return 0;
}
    