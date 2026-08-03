#include "inputs.h"

#include <stdint.h>

int8_t BUFFER_A[${bufferA}] = {
    ${test_data if test_data is not None else 0}
};

int8_t BUFFER_As[${Nsample}][${bufferA}] = {
    %for sample in samples:
    {${sample if sample is not None else 0}},
    %endfor
};

int8_t BUFFER_B[${bufferB}] = {0};

int8_t LABELS[${Nsample}] = {${test_labels if test_labels is not None else 0}};
