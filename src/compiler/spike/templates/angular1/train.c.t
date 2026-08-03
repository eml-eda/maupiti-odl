#include "train.h"

#include <stdint.h>
#include "protos.h"
#include "inputs.h"
#include "network.h"

uint32_t sqrt64(uint64_t value) {
    if (value < 3) return 1;

    uint32_t b = 0;
    
    uint32_t a = 1 << 10;

    for(int i = 0; i < 70; i++) {
        b = value / a; a = (a+b) /2;
        if(a==b) {
            return a;}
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


int train(int index) {
    // Train the index-th prototype with the savec samples.
    int64_t accumulator[${protoSize}] = {0};
    int8_t BUFFER_A_COPY[${bufferA}] = {0};
    

    if (protoCount <= index) {protoCount += 1;}

    for(int16_t j = 0; j < protoSize; j++) {
        accumulator[j] = ((int64_t) protos[index*protoSize + j])*sampleCount[index];
    }

    for(int i = 0; i < ${Nsample}; i++) {
        if (LABELS[i] == index) {
            for (int16_t j = 0; j < ${bufferA}; j++) {
                BUFFER_A_COPY[j] = BUFFER_As[i][j];
            }
            sampleCount[index] += 1;
            int8_t* out = network(BUFFER_A_COPY, BUFFER_B);
            int32_t *buffer = (int32_t*) out;
            for(int16_t j = 0; j < protoSize; j++) {
                accumulator[j] += (int64_t) buffer[j];
            }
        }
    }

    for(int16_t j = 0; j < protoSize; j++) {
        protos[j + index*protoSize] = (int32_t) (accumulator[j] / sampleCount[index]);
    }

    uint32_t thisNorm = norm(protos, index);

    for(int16_t j = 0; j < protoSize; j++) {
        dp[j + index*protoSize] = (int32_t) ((((int64_t) (protos[j + index*protoSize])) << 17) / thisNorm);
    }

    return 0;
}
