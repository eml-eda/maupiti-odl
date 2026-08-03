#include "network.h"

#include <stdint.h>
#include "maupiti_nn_conv_i8_i8_i8.h"
#include "maupiti_nn_maxpool_i8.h"

//DEFINE THE DATA FOR THE NETWORK

int8_t BUFFER_IM2COL[${bufferIm2Col}] = {0};

%for idx, layer in enumerate(layers):
%if "conv" in layer.op.lower():
int8_t WEIGHTS${idx}[${len(layer.attrs["weights"])}] = {
    ${format_as_c(layer.attrs["weights"])}
};
int32_t KAPPA${idx}[${len(layer.attrs["kappaW"])}] = {
    ${format_as_c(layer.attrs["kappaW"])}
};
int32_t LAMBDA${idx}[${len(layer.attrs["lambdaW"])}] = {
    ${format_as_c(layer.attrs["lambdaW"])}
};
#define BIAS${idx}  ((void *) 0)
%endif
%endfor

// DEFINE THE NETWORK ARCHITECTURE

int8_t* network(int8_t* BUFFER_A, int8_t* BUFFER_B) {

    %for idx, layer in enumerate(layers):
    %if 'conv' in layer.op.lower():
        maupiti_nn_conv_i8_i8_i8(
            ${"BUFFER_A" if (idx%2) == 0 else "BUFFER_B"}, //pIn
            BUFFER_IM2COL, //pIm2ColBuffer
            BIAS${idx}, // pBias
            ${"BUFFER_B" if (idx%2) == 0 else "BUFFER_A"}, //pOut
            WEIGHTS${idx}, //pWeight
            KAPPA${idx}, //pKappa
            LAMBDA${idx}, //pLambda
            ${layer.attrs["out_mult"]}, //out_mult
            ${layer.attrs["out_shift"]}, //out_shift
            ${layer.attrs["w_in"]}, //dim_in_x
            ${layer.attrs["h_in"]}, //dim_in_y
            ${layer.attrs["ch_in"]}, // ch_in
            ${layer.attrs["w_out"]}, //dim_out_x
            ${layer.attrs["h_out"]}, //dim_out_y
            ${layer.attrs["ch_out"]}, // ch_out
            ${layer.attrs["kernel"][0]}, //dim_kernel_x
            ${layer.attrs["kernel"][1]}, // dim_kernel_y
            ${layer.attrs["padding"][0]}, // padding_y_top
            ${layer.attrs["padding"][1]}, // padding_y_bottom
            ${layer.attrs["padding"][2]}, // padding_x_left
            ${layer.attrs["padding"][3]}, // padding_x_right
            ${layer.attrs["stride"]}, // stride_x
            ${layer.attrs["stride"]}, // stride_y
            ${1 if layer.attrs["flag_relu"] else 0}, // flag_relu
            ${1 if layer.attrs["flag_batchnorm"] else 0}, // flag_batchnorm
            ${1 if layer.attrs["flag_requant"] else 0} // flag_requant
        );

    %elif "maxpool" in layer.op.lower():
        maupiti_nn_maxpool_i8(
            ${"BUFFER_A" if (idx%2) ==0 else "BUFFER_B"}, // pIn
            ${"BUFFER_B" if (idx%2) ==0 else "BUFFER_A"}, // pOut
            ${layer.attrs["w_in"]}, // dim_im_in_x
            ${layer.attrs["h_in"]}, // dim_im_in_y
            ${layer.attrs["ch_in"]}, // ch_im_in
            ${layer.attrs["w_out"]}, // dim_im_out_x
            ${layer.attrs["h_out"]}, // dim_im_out_y
            ${layer.attrs["kernel_x"]}, // dim_kernel_x
            ${layer.attrs["kernel_y"]}, // dim_kernel_y
            ${layer.attrs["pads"][0]}, // padding_t
            ${layer.attrs["pads"][1]}, // padding_b
            ${layer.attrs["pads"][2]}, // padding_l
            ${layer.attrs["pads"][3]}, // padding_r
            ${layer.attrs["strides"][0]}, // stride_x
            ${layer.attrs["strides"][1]} // stride_y
        );

    %endif
    #ifdef DEBUG${idx}
    printf("Debugging ${idx}\n");
    {
    %if idx != (len(layers) - 1):
    int8_t *buffer = BUFFER_${"B" if (idx%2) ==0 else "A"};
    %else:
    int32_t *buffer = (int32_t*) BUFFER_${"B" if (idx%2) ==0 else "A"};
    %endif
    for(int j = 0; j < GOLDEN_SIZE${idx}; j++) {
        if (GOLDEN${idx}[j] != buffer[j]) {
            printf("Error at layer ${idx} at position %d, expected %d, got %d\n", j, GOLDEN${idx}[j], buffer[j]);
            return -1;
        }
    }
    }
    #endif
    %endfor

    return BUFFER_${"B" if (idx%2) == 0 else "A"};

}