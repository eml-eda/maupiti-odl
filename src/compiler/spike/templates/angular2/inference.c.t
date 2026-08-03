
#include "inference.h"

#include <stdio.h>
#include <stdint.h>
#include "inputs.h"
#include "protos.h"
#include "network.h"

int classify(int8_t BUFFER[8]) {
    // classify an embedding
    int64_t dist = 0;
    int8_t argmax = 0;
    int64_t max = 0;
    int32_t *buffer = (int32_t*) BUFFER;

    for (int8_t i = 0; i < protoCount; i++) { // compute the argmax among the defined prototypes
        if (sampleCount[i] > 0) {
            dist = 0;

            for (int16_t j = 0; j < protoSize; j++) {
                dist += protos[i*protoSize + j]*buffer[j];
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

int accuracy()

{
    int8_t BUFFER_A_COPY[1152] = {0};
    int out_class;

    int correct = 0;
    int correctByClass[5] = {0};
    int totalByClass[5] = {0};

    for (int i = 0; i < 100; i++) {

        for (int j = 0; j < 1152; j++) {
            BUFFER_A_COPY[j] = BUFFER_As[i][j];
        }

        out_class = classify(network(BUFFER_A_COPY, BUFFER_B));

        #ifdef DEBUG
        printf("Output class: %d, Expected class: %d\n", out_class, LABELS[i]);
        #endif

        if (out_class == LABELS[i]) {correct += 1;}
        for (int class = 0; class < 5; class++) {
            if (LABELS[i] == class) {
                totalByClass[class] += 1;
                if (out_class == class) {correctByClass[class] += 1;}
            }
        
        }

    }

    for (int class = 0; class < 5; class++) {
        printf("Class %d | Correct: %d, Total: %d\n", class, correctByClass[class], totalByClass[class]);
    }

    printf("Overall | Correct: %d, Total: 100\n", correct);

    return correct;

}
