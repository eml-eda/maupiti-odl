#include "inference.h"

#include <stdio.h>
#include <stdint.h>
#include "inputs.h"
#include "protos.h"
#include "network.h"

int classify(int8_t BUFFER[${protoSize}]) {
    // classify an embedding
    uint64_t dist = 0;
    int8_t argmin = 0;
    uint64_t min = 0;
    int32_t *buffer = (int32_t*) BUFFER;
    int8_t firstProtoFound = 0;

    for (int8_t i = 0; i < protoCount; i++) { // compute the argmin among the defined prototypes
        if (sampleCount[i] > 0) {
            dist = 0;
            for (int16_t j = 0; j < protoSize; j++) {
                int32_t diff = protos[i*protoSize + j] - buffer[j];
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

int accuracy()

{
    int8_t BUFFER_A_COPY[${bufferA}] = {0};
    int out_class;

    int correct = 0;
    int correctByClass[${Nclass}] = {0};
    int totalByClass[${Nclass}] = {0};

    for (int i = 0; i < ${Nsample}; i++) {

        for (int j = 0; j < 1152; j++) {
            BUFFER_A_COPY[j] = BUFFER_As[i][j];
        }

        out_class = classify(network(BUFFER_A_COPY, BUFFER_B));

        #ifdef DEBUG
        printf("Output class: %d, Expected class: %d\n", out_class, LABELS[i]);
        #endif

        if (out_class == LABELS[i]) {correct += 1;}
        for (int class = 0; class < ${Nclass}; class++) {
            if (LABELS[i] == class) {
                totalByClass[class] += 1;
                if (out_class == class) {correctByClass[class] += 1;}
            }
        
        }

    }

    for (int class = 0; class < ${Nclass}; class++) {
        printf("Class %d | Correct: %d, Total: %d\n", class, correctByClass[class], totalByClass[class]);
    }

    printf("Overall | Correct: %d, Total: ${Nsample}\n", correct);

    return correct;

}