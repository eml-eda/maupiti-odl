#pragma once

#ifndef __PROTOS_H__
#define __PROTOS_H__

#include <stdint.h>

extern int32_t protos[${protoArraySize}];
extern int16_t sampleCount[${Nclass}];
extern int32_t norms[${Nclass}];
extern int32_t dp[${protoArraySize}];
extern int8_t protoCount;
extern int16_t protoSize;
void printProtos();
void printdp();
#endif