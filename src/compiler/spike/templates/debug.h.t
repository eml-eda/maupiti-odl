#pragma once

%for idx, tensor in enumerate(tensors):
#if defined(DEBUG${idx})
#define GOLDEN_SIZE${idx} ${tensors_len[idx]}
%if idx != len(tensors) - 1:
int8_t GOLDEN${idx}[${tensors_len[idx]}] = {
    ${tensor}
};
%else:
int32_t GOLDEN${idx}[${tensors_len[idx]}] = {
    ${tensor}
};
%endif
#endif
%endfor