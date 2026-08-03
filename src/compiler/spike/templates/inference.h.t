#pragma once

#ifndef __INFERENCE_H__
#define __INFERENCE_H__

#include <stdint.h>

int classify(int8_t BUFFER[${protoSize}]);

int accuracy();

#endif