#include "protos.h"

#include <stdint.h>
#include <stdio.h>

int32_t protos[${protoArraySize}] = {${protos}};
int16_t sampleCount[${Nclass}] = {${protocount}};
int32_t norms[${Nclass}] = {${norms}};
int8_t protoCount = ${Nclass};
int16_t protoSize = ${protoSize};

void printProtos() {
    for (int i=0; i<protoCount; i++) {
        printf("Class %d: ", i);
        for (int j=0; j<protoSize; j ++) {
            printf("%d, ", protos[i*protoSize + j]);
        }
        printf("\n");
    }
}