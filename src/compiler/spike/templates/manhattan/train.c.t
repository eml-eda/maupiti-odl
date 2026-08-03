#include "train.h"

#include <stdint.h>
#include "protos.h"
#include "inputs.h"
#include "network.h"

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

    return 0;
}
