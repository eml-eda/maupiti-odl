#include "maupiti_nn_utils.h"


void __attribute__ ((noinline)) maupiti_nn_maxpool_i8(
                                                  int8_t * pIn,
                                                  int8_t * pOut,
  uint16_t  dim_im_in_x,
  uint16_t  dim_im_in_y,
  uint16_t  ch_im_in,
  uint16_t  dim_im_out_x,
  uint16_t  dim_im_out_y,
  uint16_t  dim_kernel_x,
  uint16_t  dim_kernel_y,
  uint16_t  padding_t,
  uint16_t  padding_b,
  uint16_t  padding_l,
  uint16_t  padding_r,
  uint16_t  stride_x,
  uint16_t  stride_y)
{
  int core_id = 0;
  int n_cores = 1;
  if (dim_im_in_y < 1)
  {
    n_cores = dim_im_in_y;
  }
  int  Log2Core = 0;
  int ch_im_in_r = ch_im_in;


  int start = 0;
  int stop = dim_im_in_y;
  int   i_x, i_y;

  for (i_y = start; i_y < stop; i_y++)
  {
    for (i_x = 0; i_x < dim_im_out_x; i_x++)
    {
      /* for each output pixel */
      int8_t     *target = pIn + (i_y * dim_im_in_x + i_x) * ch_im_in_r;
      int8_t     *win_start;
      int8_t     *win_stop;
      if (i_x * stride_x - padding_l < 0)
      {
        win_start = target;
      }
      else
      {
        win_start = pIn + (i_y * dim_im_in_x + i_x * stride_x - padding_l) * ch_im_in_r;
      }

      if (i_x * stride_x - padding_l + dim_kernel_x >= dim_im_in_x)
      {
        win_stop = pIn + (i_y * dim_im_in_x + dim_im_in_x) * ch_im_in_r;
      }
      else
      {
        win_stop = pIn + (i_y * dim_im_in_x + i_x * stride_x - padding_l + dim_kernel_x) * ch_im_in_r;
      }

      /* first step is to copy over initial data */
      for (int i = 0; i< ch_im_in_r; i++) target[i] = win_start[i];

      /* start the max operation from the second part */
      win_start += ch_im_in_r;
      for (; win_start < win_stop; win_start += ch_im_in_r)
      {
        maupiti_nn_compare_and_replace_if_larger_i8(target, win_start, ch_im_in_r);
      }
    }
  }

  if (dim_im_out_y < 1)
  {
    n_cores = dim_im_out_y;
  }
  int chunck2 = (dim_im_out_y) + ((dim_im_out_y & (1-1))!=0);
  int start2 = chunck2 * core_id;
  int stop2 = dim_im_out_y;


    /* then does the pooling along y axis */
  for (i_y = start2; i_y < stop2; i_y++)
  {
    /* for each output row */
    int8_t *target = pOut + i_y * dim_im_out_x * ch_im_in_r;
    int8_t *row_start;
    int8_t *row_end;
    /* setting the starting row */
    if (i_y * stride_y - padding_t < 0)
    {
      row_start = pIn;
    }
    else
    {
      row_start = pIn + (i_y * stride_y - padding_t) * dim_im_in_x * ch_im_in_r;
    }
    /* setting the stopping row */
    if (i_y * stride_y - padding_t + dim_kernel_y >= dim_im_in_y)
    {
      row_end = pIn + dim_im_in_y * dim_im_in_x * ch_im_in_r;
    }
    else
    {
      row_end = pIn + (i_y * stride_y - padding_t + dim_kernel_y) * dim_im_in_x * ch_im_in_r;
    }

    /* copy over the first row */
    for (int i = 0; i< dim_im_out_x * ch_im_in_r; i++)
    {
      target[i] = (int8_t) row_start[i];
    }
    /* move over to next row */
    row_start += ch_im_in_r * dim_im_in_x;

    for (; row_start < row_end; row_start += dim_im_in_x * ch_im_in_r)
    {
      maupiti_nn_compare_and_replace_if_larger_i8(target, row_start, dim_im_out_x * ch_im_in_r);
    }
  }
}
