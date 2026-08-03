#ifndef __MAUPITINN_UTILS__
#define __MAUPITINN_UTILS__
#define VANILLA 1


#include <stddef.h>
#include <stdint.h>
#define max(x,y) (x^((x^y)&-(x < y)))



#define MemoryFence()                                        asm volatile("":::"memory")

#define bitext(x,size,off) (((x) >> off) & ((1<<size)-1)) //Shift and take size bits
#define bitextu(x,size,off) (((x) >> off) & ((1<<size)-1)) //Shift and take size bits

#define bitins(dst,not_mask_imm,src,mask_imm,off)            ((dst<<(8-off))|((src&not_mask_imm)))

#define PACK_INT8_SIZE(x)                                    (x)
#define PACK_INT4_SIZE(x)                                    ((x) >> 1)

#define pack(x,y,z,t)                                      ((((uint32_t) x) << 24) | (((uint32_t) y) << 16) | (((uint32_t) z) << 8)  | (((uint32_t) t) << 0)) 
#ifndef VANILLA
#define SumDotp4(a, b, c)                                  	 asm ("sdotsp.b %0, %1, %2": "+r"(c)  : "r"(a), "r"(b));
#ifndef ONLY8
#define SumDotp8(a, b, c)                                    asm ("sdotsp.h %0, %1, %2": "+r"(c)  : "r"(a), "r"(b));
#else
#define SumDotp8(a, b, c)                                    asm ("sdotsp.b %0, %1, %2\n\tsdotsp.b %2, %1, %0": "+r"(c)  : "r"(a), "r"(b));
#endif
#endif


#define clip4(x)                                             (((x)<=0)?(0):(((x)>=(15))?(15):(x)))
#define clip8(x)                                             (((x)<=0)?(0):(((x)>=(255))?(255):(x)))
#define clip32(x)                                             (((x)<=0)?(0):(((x)>=(4294967296))?(429496729655):(x)))

#define clips8(x)                                               (((x)<=-((127)+1))?(-((127)+1)):(((x)>=(127))?(127):(x)))
#define clip32s(x)                                              (((x)<=0)?(0):(((x)>=(-2147483648))?(2147483647):(x)))

static inline void max4(uint8_t *x,uint8_t *y,uint8_t *z) {
    z[0] = (x[0]>y[0] ? x[0]:y[0]); 
    z[1] = (x[1]>y[1] ? x[1]:y[1]); 
    z[2] = (x[2]>y[2] ? x[2]:y[2]); 
    z[3] = (x[3]>y[3] ? x[3]:y[3]); 
}

static void maxs4(int8_t *x,int8_t *y,int8_t *z) {
    z[0] = (x[0]>y[0] ? x[0]:y[0]); 
    z[1] = (x[1]>y[1] ? x[1]:y[1]); 
    z[2] = (x[2]>y[2] ? x[2]:y[2]); 
    z[3] = (x[3]>y[3] ? x[3]:y[3]); 
}

static inline uint32_t max8(uint32_t x,uint32_t y) {
    uint32_t out = 0;
    uint8_t a, b;
    for(int i =28; i>=0; i-=4) {
      a = bitextu(x,4,i);
      b = bitextu(y,4,i);
      out|= (max(a,b)<<i);
    }
    return out;
}
// 8x8
static void __attribute__((noinline)) maupiti_nn_im2col_u8_to_u8(uint8_t * pInput, uint8_t * pOutput, unsigned int blockSize)
{

  int lfover = blockSize;
  while(lfover)
  {
    *((uint8_t*)pOutput) = *((uint8_t*)pInput);
    pOutput++;
    pInput++;
    lfover--;
  }
}

static void __attribute__((noinline)) maupiti_nn_im2col_i8_to_i8(int8_t * pInput, int8_t * pOutput, unsigned int blockSize)
{
  int lfover = blockSize;

  while (lfover)
  {
    int8_t extr;
    *((int8_t*)pOutput) = *((int8_t*)pInput);
    pOutput++;
    pInput++;
    lfover -= 1;
  }
}


// 4x4
static void __attribute__((noinline)) maupiti_zero_mem(uint8_t * pBuffer, unsigned int size)
{
  int lfover = size;

  while(lfover)
  {
    
    *pBuffer=0;
    pBuffer++;
    lfover--;
  }
}

static void __attribute__((noinline)) maupiti_zero_mem_sign(int8_t * pBuffer, unsigned int size)
{
  int lfover = size;
  while(lfover)
  {
    
    *pBuffer=-128;
    pBuffer++;
    lfover--;
  }
}

static uint8_t *__attribute__((always_inline)) maupiti_nn_u4_to_u8(uint8_t *pSrc, uint8_t *pDst)
{
  uint32_t Src = *((uint32_t*) pSrc);
  uint8_t bext1, bext2, bext3, bext4;

  pSrc+=4;

  bext1 = (uint8_t) bitextu((unsigned int) Src, 4, 0);
  bext2 = (uint8_t) bitextu((unsigned int) Src, 4, 4);
  bext3 = (uint8_t) bitextu((unsigned int) Src, 4, 8);
  bext4 = (uint8_t) bitextu((unsigned int) Src, 4, 12);
  *((uint32_t*)pDst) = pack((uint8_t) bext1, (uint8_t) bext2, (uint8_t) bext3, (uint8_t) bext4);
  MemoryFence();
  pDst+=4;
  bext1 = (uint8_t) bitextu((unsigned int) Src, 4, 16);
  bext2 = (uint8_t) bitextu((unsigned int) Src, 4, 20);
  bext3 = (uint8_t) bitextu((unsigned int) Src, 4, 24);
  bext4 = (uint8_t) bitextu((unsigned int) Src, 4, 28);
  *((uint32_t*)pDst) = pack((uint8_t) bext1, (uint8_t) bext2, (uint8_t) bext3, (uint8_t) bext4);

  return pSrc;
}

static void __attribute__((noinline)) maupiti_nn_im2col_u4(uint8_t * pInput, uint8_t * pOutput, unsigned int blockSize)
{
  unsigned int blkCnt = blockSize >> 3u;
  int lfover = blockSize & 0x7;
  uint8_t *pIn = pInput;

  for (int i = 0; i<blkCnt; i++)
  {
    *((uint32_t*)pOutput) = *((uint32_t*)pInput);
    MemoryFence();
    pOutput+=4;
    pInput+=4;
  }
  while(lfover) 
  {
  *pOutput = *pInput;
  pOutput++;
  pInput++;
  lfover-=2;
  }
}

static int32_t __attribute__((noinline)) maupiti_nn_bn_quant_i8_noclip (
  int32_t phi,
  int32_t k,
  int32_t lambda,
  int8_t d
  ) {
  int32_t integer_image_phi = (k * phi) + lambda;
  int32_t x = (integer_image_phi) >> d;
  
  return x;
}

static int8_t __attribute__((noinline)) maupiti_nn_bn_quant_i8 (
  int32_t phi,
  int32_t k,
  int32_t lambda,
  int8_t d
  ) {
  int32_t integer_image_phi = (k * phi) + lambda;
  int32_t x = (integer_image_phi) >> d;
  int8_t res = clips8(x);
  return res;
}

static uint8_t __attribute__((noinline)) maupiti_nn_bn_quant_u4 (
  int32_t phi,
  int32_t k,
  int32_t lambda,
  int8_t  d
) {
  int32_t integer_image_phi = (k * phi) + lambda;
  int32_t x = (integer_image_phi) >> d;
  uint8_t res = clip4(x);
  return res;
}

static uint8_t __attribute__((noinline)) maupiti_nn_quant_u4(
  int32_t phi,
  int16_t m,
  int8_t  d
) {
  int32_t x = (m * phi) >> d;
  uint8_t res = clip4(x);
  return res;
}

static int8_t *__attribute__((always_inline)) maupiti_nn_i4_to_i8( int8_t *pSrc, int8_t *pDst)
{
  int Src = *((int*) pSrc);
  int8_t bext1, bext2, bext3, bext4;

  pSrc+=4;

  bext1 = (int8_t) bitext((int) Src, 4, 0);
  bext2 = (int8_t) bitext((int) Src, 4, 4);
  bext3 = (int8_t) bitext((int) Src, 4, 8);
  bext4 = (int8_t) bitext((int) Src, 4, 12);
  *((int*)pDst) = pack((int8_t) bext1, (int8_t) bext2, (int8_t) bext3, (int8_t) bext4);
   MemoryFence();
  pDst+=4;
  bext1 = (int8_t) bitext((int) Src, 4, 16);
  bext2 = (int8_t) bitext((int) Src, 4, 20);
  bext3 = (int8_t) bitext((int) Src, 4, 24);
  bext4 = (int8_t) bitext((int) Src, 4, 28);
  *((int*)pDst) = pack((int8_t) bext1, (int8_t) bext2, (int8_t) bext3, (int8_t) bext4);

  return pSrc;
}
static uint8_t __attribute__((noinline)) maupiti_nn_bn_quant_u8 (
  int32_t phi,
  int32_t k,
  int32_t lambda,
  int8_t  d
) {
  int32_t integer_image_phi = (k * phi) + lambda;
  int32_t x = (integer_image_phi) >> d;
  uint8_t res = clip8(x);
  return res;
}

static uint8_t __attribute__((noinline)) maupiti_nn_quant_u8(
  int32_t phi,
  int16_t m,
  int8_t  d
) {
  int32_t x = (m * phi) >> d;
  uint8_t res = clip8(x);
  return res;
}

static int8_t __attribute__((noinline)) maupiti_nn_quant_i8 (
  int32_t phi,
  int16_t m,
  int8_t d
  ) {
  int32_t x = (m * phi) >> d;
  int8_t res = clips8(x);
  return res;
}

static uint32_t __attribute__((noinline)) maupiti_nn_bn_quant_u32 (
  int32_t phi,
  int32_t k,
  int32_t lambda,
  int32_t  d
) {
  int32_t integer_image_phi = (k * phi) + lambda;
  int32_t x = (integer_image_phi) >> d;
  uint32_t res = clip32s(x);
  return res;
}

static uint32_t __attribute__((noinline)) maupiti_nn_quant_u32(
  int32_t phi,
  int16_t m,
  int32_t  d
) {
  int32_t x = (m * phi) >> d;
  uint32_t res = clip32s(x);
  return res;
}


static void __attribute__((noinline)) maupiti_nn_compare_and_replace_if_larger_u8(uint8_t * base,
                                                uint8_t * target,
                                                uint16_t length)
{
  uint8_t *pIn = base;
  uint8_t *pCom = target;
  uint8_t *inp;
  uint8_t *com;
  int cnt = length >> 2;

  while(cnt > 0u)
  {
    inp = ((uint8_t*)pIn);
    com = ((uint8_t*)pCom);

    max4(inp,com,pIn);

    pCom+=4;
    pIn+=4;
    cnt--;
  }

  int left = length & 0x3;
  while (left>0u)
  {
    if(*pIn<*pCom)
      *pIn=*pCom;
    
    pIn++;
    pCom++;
    left--;
  }
}

static void __attribute__((noinline)) maupiti_nn_compare_and_replace_if_larger_i8(
    int8_t * base, int8_t * target, uint16_t length) {
  int8_t *pIn = base;
  int8_t *pCom = target;
  int8_t *inp;
  int8_t *com;
  int cnt = length >> 2;

  while (cnt > 0u) {

    inp = ((int8_t*)pIn);
    com = ((int8_t*)pCom);

    maxs4(inp,com,pIn);

    pCom += 4;
    pIn += 4;
    cnt--;
  }

  int left = length & 0x3;
  while (left > 0u) {
    if (*pIn < *pCom)
      *pIn = *pCom;

    pIn++;
    pCom++;
    left--;
  }
}

static void __attribute__((noinline)) maupiti_nn_compare_and_replace_if_larger_u4(uint8_t * base,
                                                uint8_t * target,
                                                uint16_t length)
{
  int8_t mask = 0xf0;
  int8_t n_mask = ~ mask;
  int8_t off = 0x04;

  uint8_t *pIn = base;
  uint8_t *pCom = target;

  int cnt = length >> 2;

  while(cnt > 0u)
  {
    *((uint32_t *)pIn) = max8(*((uint32_t *)pIn), *((uint32_t *)pCom));

    pIn+=4;
    pCom+=4;

    cnt--;
  }

  int left = length & 0x3;
  while (left>0u)
  {
    uint8_t inA0 = (uint8_t) bitextu((unsigned int) *pIn, 4, 4);
    uint8_t inA1 = (uint8_t) bitextu((unsigned int) *pIn, 4, 0);
    uint8_t inB0 = (uint8_t) bitextu((unsigned int) *pCom, 4, 4);
    uint8_t inB1 = (uint8_t) bitextu((unsigned int) *pCom, 4, 0);

    if(inA0<inB0)
      inA0=inB0;

    if(inA1<inB1)
      inA1=inB1;

    *((uint8_t*)pIn) = bitins(inA0, n_mask, inA1, mask, off);

    pIn++;
    pCom++;
    left--;
  }
}


#endif
