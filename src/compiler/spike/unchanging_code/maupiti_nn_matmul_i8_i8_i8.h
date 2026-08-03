#include "maupiti_nn_utils.h"


uint8_t* __attribute__((noinline)) maupiti_nn_matmul_i8_i8_i8(
                        int8_t *pIn,
                        int8_t *pBias,
                        int8_t *pOut,
                        int8_t *pOut2,
                        int8_t *pWeight,
                        int32_t *pKappa,
                        int32_t *pLambda,
                        uint16_t out_mult,
                        uint16_t out_shift,
                        uint16_t num_col_im2col,
                        uint16_t ch_out,
                        uint8_t flag_relu,
                        uint8_t flag_batch_norm,
                        uint8_t flag_requant)
{

  uint32_t vecB1;
  uint32_t vecB2;
  uint32_t vecA1;
  uint32_t vecA2;
  uint32_t vecA3;
  uint32_t vecA4;

  uint16_t ch_out_r = flag_requant ? PACK_INT8_SIZE(ch_out) : (ch_out<<2);

  uint16_t num_col_im2col_w = PACK_INT8_SIZE(num_col_im2col);

  //uint8_t *pOut2 = pOut + ch_out_r;
  int8_t *pA1 = pWeight;

  uint16_t chan_left = ch_out & 0x3;

  for(int i=0; i < (ch_out >> 2); i++)
  {
    int8_t *pB1 =  pIn;
    int8_t *pB2 = (pB1 + num_col_im2col);
    int8_t *pA2 = (pA1 + num_col_im2col_w);
    int8_t *pA3 = (pA2 + num_col_im2col_w);
    int8_t *pA4 = (pA3 + num_col_im2col_w);

    int sum1 = 0;
    int sum2 = 0;
    int sum3 = 0;
    int sum4 = 0;
    int sum5 = 0;
    int sum6 = 0;
    int sum7 = 0;
    int sum8 = 0;

    if (pBias != NULL)
    {
      sum1 = ((int) (*pBias++));
      sum2 = ((int) (*pBias++));
      sum3 = ((int) (*pBias++));
      sum4 = ((int) (*pBias++));

      sum5 = sum1;
      sum6 = sum2;
      sum7 = sum3;
      sum8 = sum4;
    }

    #ifndef VANILLA
    for(int j=0; j<(num_col_im2col_w >> 2); j++)
    {
      vecB1 = *((uint32_t*)pB1);
      vecB2 = *((uint32_t*)pB2);

      vecA1 = *((uint32_t*)pA1);
      vecA2 = *((uint32_t*)pA2);
      vecA3 = *((uint32_t*)pA3);
      vecA4 = *((uint32_t*)pA4);
      asm volatile("": : :"memory");

      SumDotp4(vecB1, vecA1, sum1);
      SumDotp4(vecB1, vecA2, sum2);
      SumDotp4(vecB1, vecA3, sum3);
      SumDotp4(vecB1, vecA4, sum4);

      SumDotp4(vecB2, vecA1, sum5);
      SumDotp4(vecB2, vecA2, sum6);
      SumDotp4(vecB2, vecA3, sum7);
      SumDotp4(vecB2, vecA4, sum8);

      pA1+=4;
      pA2+=4;
      pA3+=4;
      pA4+=4;
      pB1+=4;
      pB2+=4;
    }
    uint16_t col_cnt_im2col = num_col_im2col & 0x3;
    #else
    uint16_t col_cnt_im2col = num_col_im2col;
    #endif

    while (col_cnt_im2col)
    {
      int8_t inA1 = *pA1++;
      int8_t inA2 = *pA2++;
      int8_t inA3 = *pA3++;
      int8_t inA4 = *pA4++;
      int8_t inB1 = *pB1++;
      int8_t inB2 = *pB2++;
      asm volatile("": : :"memory");

      sum1 += inA1 * inB1;
      sum2 += inA2 * inB1;
      sum3 += inA3 * inB1;
      sum4 += inA4 * inB1;
      sum5 += inA1 * inB2;
      sum6 += inA2 * inB2;
      sum7 += inA3 * inB2;
      sum8 += inA4 * inB2;
      col_cnt_im2col--;
    }
    if(!flag_requant && flag_relu && flag_batch_norm) {
        *((int32_t*)pOut) = maupiti_nn_bn_quant_i8_noclip(sum1, *pKappa, *pLambda, out_shift);
        pOut+=4;
        *((int32_t*)pOut2) = maupiti_nn_bn_quant_i8_noclip(sum5, *pKappa, *pLambda, out_shift);
        pOut2+=4;
        pKappa++;
        pLambda++;

        *((int32_t*)pOut) = maupiti_nn_bn_quant_i8_noclip(sum2, *pKappa, *pLambda, out_shift);
        pOut+=4;
        *((int32_t*)pOut2) = maupiti_nn_bn_quant_i8_noclip(sum6, *pKappa, *pLambda, out_shift);
        pOut2+=4;
        pKappa++;
        pLambda++;

        *((int32_t*)pOut) = maupiti_nn_bn_quant_i8_noclip(sum3, *pKappa, *pLambda, out_shift);
        pOut+=4;
        *((int32_t*)pOut2) = maupiti_nn_bn_quant_i8_noclip(sum7, *pKappa, *pLambda, out_shift);
        pOut2+=4;
        pKappa++;
        pLambda++;

        *((int32_t*)pOut) = maupiti_nn_bn_quant_i8_noclip(sum4, *pKappa, *pLambda, out_shift);
        pOut+=4;
        *((int32_t*)pOut2) = maupiti_nn_bn_quant_i8_noclip(sum8, *pKappa, *pLambda, out_shift);
        pOut2+=4;
        pKappa++;
        pLambda++;
    }
    else if (flag_batch_norm && flag_relu)
    {
        *pOut = maupiti_nn_bn_quant_i8(sum1, *pKappa, *pLambda, out_shift);
        pOut++;
        *pOut2 = maupiti_nn_bn_quant_i8(sum5, *pKappa, *pLambda, out_shift);
        pOut2++;
        pKappa++;
        pLambda++;

        *pOut = maupiti_nn_bn_quant_i8(sum2, *pKappa, *pLambda, out_shift);
        pOut++;
        *pOut2 = maupiti_nn_bn_quant_i8(sum6, *pKappa, *pLambda, out_shift);
        pOut2++;
        pKappa++;
        pLambda++;

        *pOut = maupiti_nn_bn_quant_i8(sum3, *pKappa, *pLambda, out_shift);
        pOut++;
        *pOut2 = maupiti_nn_bn_quant_i8(sum7, *pKappa, *pLambda, out_shift);
        pOut2++;
        pKappa++;
        pLambda++;

        *pOut = maupiti_nn_bn_quant_i8(sum4, *pKappa, *pLambda, out_shift);
        pOut++;
        *pOut2 = maupiti_nn_bn_quant_i8(sum8, *pKappa, *pLambda, out_shift);
        pOut2++;
        pKappa++;
        pLambda++;
    }
    else
    {
      if (flag_relu == 1)
      {
        *pOut = maupiti_nn_quant_i8(sum1, out_mult, out_shift);
        pOut++;
        *pOut = maupiti_nn_quant_i8(sum2, out_mult, out_shift);
        pOut++;
        *pOut = maupiti_nn_quant_i8(sum3, out_mult, out_shift);
        pOut++;
        *pOut = maupiti_nn_quant_i8(sum4, out_mult, out_shift);
        pOut++;

        *pOut2 = maupiti_nn_quant_i8(sum5, out_mult, out_shift);
        pOut2++;
        *pOut2 = maupiti_nn_quant_i8(sum6, out_mult, out_shift);
        pOut2++;
        *pOut2 = maupiti_nn_quant_i8(sum7, out_mult, out_shift);
        pOut2++;
        *pOut2 = maupiti_nn_quant_i8(sum8, out_mult, out_shift);
        pOut2++;
      }
      else 
      {
        *pOut = (int8_t) clips8(sum1 >> out_shift);
        pOut++;
        *pOut = (int8_t) clips8(sum2 >> out_shift);
        pOut++;
        *pOut = (int8_t) clips8(sum3 >> out_shift);
        pOut++;
        *pOut = (int8_t) clips8(sum4 >> out_shift);
        pOut++;

        *pOut2 = (int8_t) clips8(sum5 >> out_shift);
        pOut2++;
        *pOut2 = (int8_t) clips8(sum6 >> out_shift);
        pOut2++;
        *pOut2 = (int8_t) clips8(sum7 >> out_shift);
        pOut2++;
        *pOut2 = (int8_t) clips8(sum8 >> out_shift);
        pOut2++;
      } 

    }
    pA1+=(3 * num_col_im2col_w);
  }
   while(chan_left)
  {
    int8_t *pB1 = pIn;
    int8_t *pB2 = (pB1 + num_col_im2col);
    int sum1 = 0;
    if (pBias != NULL)
      sum1 = ((int) (*pBias++));
    int sum2 = sum1;

    #ifndef VANILLA
    for(int j=0; j < (num_col_im2col_w >> 2); j++)
    {
      vecA1 = *((int32_t*) pA1);
      vecB1 = *((uint32_t*) pB1);
      vecB2 = *((uint32_t*) pB2);
      asm volatile("": : :"memory");

      SumDotp4(vecB1, vecA1, sum1);
      SumDotp4(vecB2, vecA1, sum2);

      pA1+=4;
      pB1+=4;
      pB2+=4;
    }
    uint16_t col_cnt_im2col = num_col_im2col & 0x3;
    #else
    uint16_t col_cnt_im2col = num_col_im2col;
    #endif

    while(col_cnt_im2col)
    {
      int8_t inA1 = *pA1++;
      int8_t inB1 = *pB1++;
      int8_t inB2 = *pB2++;
      asm volatile("": : :"memory");
      sum1 += inA1 * inB1;
      sum2 += inA1 * inB2;

      col_cnt_im2col--;
    }

    if (!flag_requant && flag_batch_norm && flag_relu) {
        *((int32_t*)pOut) = maupiti_nn_bn_quant_i8_noclip(sum1, *pKappa, *pLambda, out_shift);
        pOut+=4;
        *((int32_t*)pOut2) = maupiti_nn_bn_quant_i8_noclip(sum2, *pKappa, *pLambda, out_shift);
        pOut2+=4;
        pKappa++;
        pLambda++;

    } else if (flag_batch_norm && flag_relu)
    {
      *pOut = maupiti_nn_bn_quant_i8(sum1, *pKappa, *pLambda, out_shift);
      pOut++;
      *pOut2 = maupiti_nn_bn_quant_i8(sum2, *pKappa, *pLambda, out_shift);
      pOut2++;
      pKappa++;
      pLambda++;
    }
    else
    {
      if (flag_relu == 1)
      {
        *pOut = maupiti_nn_quant_i8(sum1, out_mult, out_shift);
        pOut++;
        *pOut2 = maupiti_nn_quant_i8(sum2, out_mult, out_shift);
        pOut2++;
      }
      else
      {
        *pOut = (int8_t) clips8(sum1 >> out_shift);
        pOut++;
        *pOut2 = (int8_t) clips8(sum2 >> out_shift);
        pOut2++;
      }
    }
    chan_left--;
  }
  pOut+=ch_out_r;
  return pOut;
}