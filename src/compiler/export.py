import os
import numpy as np
from mako.lookup import TemplateLookup
import onnx_graphsurgeon as gs
import shutil
from src.training.utils import load_calibration

def read_tensor_txt(file_path):
    # Legge il formato custom strambo di Plinio
    if not os.path.exists(file_path):
        return 0
    with open(file_path, "r") as f:
        shape = f.readline()
        values = f.readlines()
    values = [*map(lambda x: x.strip(), values)]
    len_data=  len(values)
    data = " ".join(values)
    return data, len_data   

def format_as_c(value):
    if isinstance(value, list):
        return ", ".join([format_as_c(int(v)) for v in value])
    elif isinstance(value, str):
        return f'"{value}"'
    else:
        return str(value)
    
def reshape_first_matmul_as_conv(d: list[str], shape: tuple[int, int, int, int]):
    import numpy as np
    # transfor into torch tensor, reshape, and return a list
    tens =  np.asarray(d).reshape(*shape)
    return tens.transpose(0,2,3,1).flatten().tolist()

def export(
        graph: gs.Graph,
        spike_template_dir: str,
        maupiti_template_dir,
        data_dir: str,
        spike_dir: str,
        maupiti_dir: str,
        reshape_node_idx: int = None,
        dist: str = "euclidean",
        calibration_path: str = "calibration_gesture" # this is the one used to get gesture dataset, calibrated with NCM
    ):
    """
    Export algorithm from dumped features and graph.
    """
    os.makedirs(spike_dir, exist_ok=True)

    bufferA, bufferB = list(), list()
    bufferIm2Col = list()

    # Get the two largest buffers in the graph
    for idx, layer in enumerate(graph.nodes):
        bufferIN = np.prod(layer.inputs[0].shape)
        bufferOUT = np.prod(layer.outputs[0].shape)
        if (idx % 2) == 0:
            bufferA.append(bufferIN)
            bufferB.append(bufferOUT)
        else:
            bufferB.append(bufferIN)
            bufferA.append(bufferOUT)

        if "conv" in layer.op.lower():
            bufferIm2Col.append(
                layer.attrs["ch_in"]
                * layer.attrs["kernel"][0]
                * layer.attrs["kernel"][1]
                * 2
            )
    bufferA = max(bufferA)
    bufferB = max(bufferB)
    bufferIm2Col = max(bufferIm2Col)

    protos, protoArraySize = read_tensor_txt(os.path.join(data_dir, "protos.txt"))
    protocount, _ = read_tensor_txt(os.path.join(data_dir, "proto_counts.txt"))
    
    test_labels, Nsample = read_tensor_txt(os.path.join(data_dir, "labels.txt"))

    lookup = TemplateLookup(directories=[spike_template_dir], strict_undefined=True)
    
    # Fill the network.c and network.h files

    # reshape the node's weight
    if reshape_node_idx is not None:

        reshape_node_idx = reshape_node_idx%len(graph.nodes)
        node = graph.nodes[reshape_node_idx]
        prev = graph.nodes[reshape_node_idx-1]

        node.attrs["weights"] = reshape_first_matmul_as_conv(
            node.attrs["weights"],
            (
                node.attrs["ch_out"],
                prev.attrs["ch_out"],
                prev.attrs["w_out"],
                prev.attrs["h_out"],
            ),
        )
    
    networkc = lookup.get_template("network.c.t")
    te = networkc.render(
        layers = graph.nodes,
        bufferA = bufferA,
        bufferB = bufferB,
        bufferIm2Col = bufferIm2Col,
        format_as_c = format_as_c,
    )
    with open(os.path.join(spike_dir, "network.c"), "w") as f:
        f.write(te)

    networkh = lookup.get_template("network.h.t")
    te = networkh.render(
        bufferA = bufferA,
        bufferB = bufferB,
    )
    with open(os.path.join(spike_dir, "network.h"), "w") as f:
        f.write(te)
    
    test_data, len_data = read_tensor_txt(os.path.join(data_dir, "input_quantizer.txt"))
    
    tensors = []
    tensors_lens = []



    for idx, layer in enumerate(graph.nodes):
        
        d, l = read_tensor_txt(os.path.join(data_dir, f"out_layer{idx}.txt"))
        tensors_lens.append(l)
        tensors.append(d)

    samples = [
        read_tensor_txt(os.path.join(data_dir, f"samples/sample{i}.txt"))[0] for i in range(Nsample)
    ]

    # Fill the inputs.c and inputs.h files

    inputsc = lookup.get_template("inputs.c.t")
    te = inputsc.render(
        bufferA = bufferA,
        bufferB = bufferB,
        samples = samples,
        Nsample = Nsample,
        test_labels = test_labels,
        test_data = test_data,
    )

    with open(os.path.join(spike_dir, "inputs.c"), "w") as f:
        f.write(te)

    inputsh = lookup.get_template("inputs.h.t")
    te = inputsh.render(
        bufferA = bufferA,
        bufferB = bufferB,
        Nsample = Nsample,
    )

    with open(os.path.join(spike_dir, "inputs.h"), "w") as f:
        f.write(te)

    main = lookup.get_template("main.c.t")
    te = main.render(
        cks = [int(ck) for ck in protocount.split(',') if ck]
    )

    with open(os.path.join(spike_dir, "main.c"), "w") as f:
        f.write(te)

    inferenceh = lookup.get_template("inference.h.t")

    te = inferenceh.render(
        protoSize = graph.nodes[-1].attrs["ch_out"],
    )

    with open(os.path.join(spike_dir, "inference.h"), "w") as f:
        f.write(te)

    debugh = lookup.get_template("debug.h.t")
    te = debugh.render(
        tensors = tensors,
        tensors_len = tensors_lens
    )
    with open(os.path.join(spike_dir, "debug.h"), "w") as f:
        f.write(te)
    
    lookup = TemplateLookup(directories=[spike_template_dir + '/' + dist], strict_undefined=True)

    norms, _ = read_tensor_txt(os.path.join(data_dir, "norms.txt"))
    dp, _ = read_tensor_txt(os.path.join(data_dir, "dp.txt"))

    protosc = lookup.get_template("protos.c.t")

    te = protosc.render(
        protoArraySize = protoArraySize,
        protos = protos,
        Nclass = protoArraySize // graph.nodes[-1].attrs["ch_out"],
        protocount = protocount,
        protoSize = graph.nodes[-1].attrs["ch_out"],
        norms = norms,
        dp = dp
    )

    with open(os.path.join(spike_dir, "protos.c"), "w") as f:
        f.write(te)

    protosh = lookup.get_template("protos.h.t")

    te = protosh.render(
        protoArraySize = protoArraySize,
        Nclass = protoArraySize // graph.nodes[-1].attrs["ch_out"],
    )

    with open(os.path.join(spike_dir, "protos.h"), "w") as f:
        f.write(te)

    inferencec = lookup.get_template("inference.c.t")

    te = inferencec.render(
        bufferA = bufferA,
        bufferB = bufferB,
        Nsample = Nsample,
        protoSize = graph.nodes[-1].attrs["ch_out"],
        Nclass = protoArraySize // graph.nodes[-1].attrs["ch_out"],
    )

    with open(os.path.join(spike_dir, "inference.c"), "w") as f:
        f.write(te)

    trainc = lookup.get_template("train.c.t")

    te = trainc.render(
        protoSize = graph.nodes[-1].attrs["ch_out"],
        bufferA = bufferA,
        Nsample= Nsample,
    )

    with open(os.path.join(spike_dir, "train.c"), "w") as f:
        f.write(te)

    shutil.copytree("./src/compiler/spike/unchanging_code/", spike_dir, dirs_exist_ok=True)

    lookup = TemplateLookup(directories=[maupiti_template_dir], strict_undefined=True)

    # -------------------------------------------------------------------------------------

    os.makedirs(maupiti_dir, exist_ok=True)

    ncmc = lookup.get_template(f"ncm_{dist}.c.t")
    te = ncmc.render(
        protoArraySize = protoArraySize,
        protos = protos,
        Nclass = protoArraySize // graph.nodes[-1].attrs["ch_out"],
        norms = norms,
        dp = dp,
        protocount = protocount,
        protoSize = graph.nodes[-1].attrs["ch_out"],
    )

    with open(os.path.join(maupiti_dir, "ncm.c"), "w") as f:
        f.write(te)

    min_pixel_covered, max_pixel_hand, scales, shift = load_calibration(calibration_path + "/output_covered.csv", calibration_path + "/output_hand.csv")

    mainc = lookup.get_template("main.c.t")
    te = mainc.render(
        bufferA = bufferA,
        bufferB = bufferB,
        min_values = ', '.join(str(_) for _ in min_pixel_covered),
        scales = ', '.join(str(_) for _ in scales),
        shift = shift,
    )

    with open(os.path.join(maupiti_dir, "main.c"), "w") as f:
        f.write(te)

    mainc = lookup.get_template("main_calibration.c.t")
    te = mainc.render(
        bufferA = bufferA,
        bufferB = bufferB,
        min_values = ', '.join(str(_) for _ in min_pixel_covered),
        scales = ', '.join(str(_) for _ in scales),
        shift = shift,
    )

    with open(os.path.join(maupiti_dir, "main_calibration.c"), "w") as f:
        f.write(te)

    mainc = lookup.get_template("main_latency100.c.t")
    te = mainc.render(
        bufferA = bufferA,
        bufferB = bufferB,
        min_values = ', '.join(str(_) for _ in min_pixel_covered),
        scales = ', '.join(str(_) for _ in scales),
        shift = shift,
    )

    with open(os.path.join(maupiti_dir, "main_latency100.c"), "w") as f:
        f.write(te)

    mainc = lookup.get_template("main_latency20.c.t")
    te = mainc.render(
        bufferA = bufferA,
        bufferB = bufferB,
        min_values = ', '.join(str(_) for _ in min_pixel_covered),
        scales = ', '.join(str(_) for _ in scales),
        shift = shift,
    )

    with open(os.path.join(maupiti_dir, "main_latency20.c"), "w") as f:
        f.write(te)

    with open(os.path.join(spike_dir, "network.c"), 'r') as f:
        txt = f.read().replace('#include "maupiti_nn_conv_i8_i8_i8.h"\n#include "maupiti_nn_maxpool_i8.h"', '#include "maupiti_nn_kernels.h"')
        txt = txt.replace('#include "network.h"', "")

    with open(os.path.join(maupiti_dir, "network.c"), 'w') as f:
        f.write(txt)

    memory = {
        "activations" : bufferA + bufferB + bufferIm2Col,
        "prototypes" : protoArraySize*4 + len(protocount.split(','))*2 + 3,
        "accumulator" : graph.nodes[-1].attrs["ch_out"]*8,
        "network" : sum(len(layer.attrs["weights"]) + 4*len(layer.attrs["lambdaW"]) + 4*len(layer.attrs["kappaW"]) for layer in graph.nodes if "conv" in layer.op.lower())
    }

    if dist == "angular2":
        memory["prototypes"] += len(protocount.split(','))*4 # for the norms
    elif dist == "angular1":
        memory["prototypes"] += protoArraySize*4 # for the dummy prototypes

    return memory