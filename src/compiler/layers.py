import numpy as np
import onnx_graphsurgeon as gs

@gs.Graph.register()
def replace_with_maupiti_fc(
    self,
    inputs,
    outputs,
    weights : np.ndarray,
    stride=1,
    bias=None,
    kappaW=None,
    lambdaW=None,
    out_shift=0,
    padding=[0],
    flag_relu=True,
    flag_bn=True,
    flag_requant=True,
    **kwargs,
):
    # Clear inputs and outputs
    for inp in inputs:
        inp.outputs.clear()
    for out in outputs:
        out.inputs.clear()

    # For now get the largest pad and use it for all sides
    padding = [max(padding) for _ in range(4)]
    assert "pad_values" not in kwargs 

    # Compute some additional variables, ch_in/ch_out are the features of the layer
    ch_out = weights.shape[1]
    ch_in = weights.shape[0]
    kernel_size = [1,1]
    h_in, w_in = 1, 1
    h_out, w_out = 1, 1

    # Reshape weights to OI, then flatten them
    weights = weights.transpose(1, 0).reshape(-1).tolist()
    # Flatten the lambdaW and kappaW
    if lambdaW is not None:
        lambdaW = lambdaW.reshape(-1).tolist()
    else:
        lambdaW = [0 for _ in range(ch_out)]
    if kappaW is not None:
        kappaW = kappaW.reshape(-1).tolist()
    else:
        kappaW = [1 for _ in range(ch_out)]

    # Even stride for now
    attributes = {
        "ch_in": ch_in,
        "ch_out": ch_out,
        "kernel": kernel_size,
        "h_in": h_in,
        "w_in": w_in,
        "h_out": h_out,
        "w_out": w_out,
        "stride": stride,
        "bias": bias,
        "kappaW": kappaW,
        "lambdaW": lambdaW,
        "out_shift": out_shift,
        "padding": padding,
        "flag_relu": flag_relu,
        "flag_batchnorm": flag_bn,
        "flag_requant": flag_requant,
        "weights": weights,
        "out_mult": 1,
    }

    return self.layer(
        op="Conv2dMaupiti",
        inputs=inputs,
        outputs=outputs,
        attrs=attributes,
    )

@gs.Graph.register()
def replace_with_maupiti_conv2d(
    self,
    inputs,
    outputs,
    weights : np.ndarray,
    stride=1,
    bias=None,
    kappaW=None,
    lambdaW=None,
    out_shift=0,
    padding=0,
    flag_relu=True,
    flag_bn=True,
    flag_requant=True,
    **kwargs,
):
    # Clear inputs and outputs
    for inp in inputs:
        inp.outputs.clear()
    for out in outputs:
        out.inputs.clear()

    # For now get the largest pad and use it for all sides
    padding = [max(padding) for _ in range(4)]
    assert "pad_values" not in kwargs or kwargs["pad_values"] == -128

    # Compute some additional variables
    ch_out = weights.shape[0]
    ch_in = weights.shape[1]
    kernel_size = [weights.shape[2], weights.shape[3]]
    if len(inputs[0].shape) == 4:
        h_in = inputs[0].shape[2]
        w_in = inputs[0].shape[3]
    else:
        h_in = inputs[0].shape[1]
        w_in = inputs[0].shape[2]
    
    if len(outputs[0].shape) == 4:
        h_out = outputs[0].shape[2]
        w_out = outputs[0].shape[3]
    else:
        h_out = outputs[0].shape[1]
        w_out = outputs[0].shape[2]

    # Reshape weights to HWC, then flatten them
    weights = weights.transpose(0, 2, 3, 1).reshape(-1).tolist()
    # Flatten the lambdaW and kappaW
    if lambdaW is not None:
        lambdaW = lambdaW.reshape(-1).tolist()
    else:
        lambdaW = [0 for _ in range(ch_out)]
    if kappaW is not None:
        kappaW = kappaW.reshape(-1).tolist()
    else:
        kappaW = [1 for _ in range(ch_out)]


    # Even stride for now
    attributes = {
        "ch_in": ch_in,
        "ch_out": ch_out,
        "kernel": kernel_size,
        "h_in": h_in,
        "w_in": w_in,
        "h_out": h_out,
        "w_out": w_out,
        "stride": stride,
        "bias": bias,
        "kappaW": kappaW,
        "lambdaW": lambdaW,
        "out_shift": out_shift,
        "padding": padding,
        "flag_relu": flag_relu,
        "flag_batchnorm": flag_bn,
        "flag_requant": flag_requant,
        "weights": weights,
        "out_mult": 1,
    }

    return self.layer(
        op="Conv2dMaupiti",
        inputs=inputs,
        outputs=outputs,
        attrs=attributes,
    )