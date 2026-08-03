#include <stdio.h>

#include "train.h"
#include "inference.h"
#include "protos.h"

int main()


{
    #ifdef DEBUG
    printf("--- Prototypes before training ----------\n");
    printProtos();
    #endif

    printf("--- Accuracy before training ------------\n");
    accuracy();

    printf("--- Training the remaining prototypes ---\n");
    %for i, ck in enumerate(cks):
    %if ck == 0:
    train(${i});
    %endif
    %endfor

    #ifdef DEBUG
    printf("--- Prototypes after training -----------\n");
    printProtos();
    #endif

    printf("--- Accuracy after training -------------\n");
    accuracy();

    return 0;

}