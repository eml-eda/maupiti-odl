import onnx
from pathlib import Path
import onnx_graphsurgeon as gs
import numpy as np
from typing import List, cast
from src.compiler.layers import replace_with_maupiti_fc, replace_with_maupiti_conv2d
from src.compiler.utils import match_first_pattern, remove_nodes
from src.compiler.export import export


def fuse_fc(graph: gs.Graph, pattern: List[str]):
    args = {}
    args["flag_bn"] = "Mul" in pattern or "Add" in pattern
    args["flag_relu"] = "Clip" in pattern
    args["flag_requant"] = "Div" in pattern
    assert "Pad" not in pattern  # No padding for FC layers
    while idxes := match_first_pattern(graph, pattern):
        start, end = idxes
        if "Flatten" in pattern:
            start += 1  # Skip the Flatten node, we need it only as a flag

        for idx in range(start, end + 1):
            # Get the info from each node
            node = cast(gs.Node, graph.nodes[idx])
            if node.op == "Constant":
                continue
            elif node.op == "Mul":
                args["mult_bits"] = node.attrs["mult_bits"]
                args["kappaW"] = node.inputs[1].values
            elif node.op == "Add":
                args["lambdaW"] = node.inputs[1].values
            elif node.op == "Div":
                args["out_shift"] = int(np.log2(node.inputs[1].values[0]))
            elif node.op == "MatMul":
                # Flattened weights of the FC are for CHW, we need HWC
                if "Flatten" in pattern:
                    inp_b4_flatten = graph.nodes[start - 1]
                    b4_flatten_input = inp_b4_flatten.inputs[0]
                    if len(b4_flatten_input.shape) == 4:
                        _, ch_out, h_out, w_out = b4_flatten_input.shape
                    else:
                        ch_out, h_out, w_out = b4_flatten_input.shape

                    out_features = node.outputs[0].shape[1]
                    weights = node.inputs[1].values.reshape(
                        ch_out, h_out, w_out, out_features
                    )
                    args["weights"] = weights.transpose(1, 2, 0, 3).reshape(
                        -1, out_features
                    )
                else:
                    args["weights"] = node.inputs[1].values
                # Weights are reshaped if the first node b4 Matmul is a Reshape/Flatten
                # None by default for now
                args["bias"] = "None"
                args.update(node.attrs)
        # Create a new node with the fused attributes
        # Subgraph inputs
        tmap = graph.tensors()
        inputs = [_ for _ in graph.nodes[start].inputs]
        outputs = [_ for _ in graph.nodes[end].outputs]
        graph.replace_with_maupiti_fc(inputs=inputs, outputs=outputs, **args)

        # Remove the nodes from the graph
        graph.cleanup().toposort()


def fuse_conv2d_bn_relu(graph: gs.Graph, pattern: List[str]):
    args = {}
    args["flag_bn"] = "Mul" in pattern and "Add" in pattern
    args["flag_relu"] = "Clip" in pattern
    args["flag_requant"] = "Div" in pattern

    while idxes := match_first_pattern(graph, pattern):
        start, end = idxes
        for idx in range(start, end + 1):
            # Get the info from each node
            node = cast(gs.Node, graph.nodes[idx])
            if node.op == "Constant":
                continue
            elif node.op == "Pad":
                args["padding"] = node.attrs["pads"]
                args["pad_values"] = node.attrs["value"]
            elif node.op == "Mul":
                args["mult_bits"] = node.attrs["mult_bits"]
                args["kappaW"] = node.inputs[1].values
            elif node.op == "Add":
                args["lambdaW"] = node.inputs[1].values
            elif node.op == "Div":
                args["out_shift"] = int(np.log2(node.inputs[1].values[0]))
            elif node.op == "Conv":
                args["weights"] = node.inputs[1].values
                # None by default for now
                args["bias"] = "None"
                args.update(node.attrs)

        # Create a new node with the fused attributes
        # Subgraph inputs
        tmap = graph.tensors()
        inputs = [_ for _ in graph.nodes[start].inputs]
        outputs = [_ for _ in graph.nodes[end].outputs]
        graph.replace_with_maupiti_conv2d(inputs=inputs, outputs=outputs, **args)

        # Remove the nodes from the graph
        graph.cleanup().toposort()

def enrich_maxpool(graph : gs.Graph):
    pattern = ["MaxPool"]
    end = 0
    while idxes := match_first_pattern(graph, pattern, start_idx = end):
        node = cast(gs.Node, graph.nodes[idxes[0]])
        assert len(node.inputs[0].shape) == 4 and len(node.outputs[0].shape) == 4
        node.attrs["w_in"] = node.inputs[0].shape[3]
        node.attrs["h_in"] = node.inputs[0].shape[2]
        node.attrs["ch_in"] = node.inputs[0].shape[1]
        node.attrs["w_out"] = node.outputs[0].shape[3]
        node.attrs["h_out"] = node.outputs[0].shape[2]
        node.attrs["ch_out"] = node.outputs[0].shape[1]


        node.attrs["kernel_x"] = node.attrs["kernel_shape"][0]
        node.attrs["kernel_y"] = node.attrs["kernel_shape"][1]
        end = idxes[0] + 1

def parse_graph(
    path: str,
    spike_template_dir: str,
    maupiti_template_dir: str,
    spike_dir: str,
    maupiti_dir: str,
    data_dir: str,
    dist: str,
    calibration_dir: str
):
    """Parse onnx graph and export from graph and dumped features to C."""
    model = onnx.load(path / "GraphModule.onnx")
    model = onnx.shape_inference.infer_shapes(model)
    graph = gs.import_onnx(model)
    graph.toposort()
    graph.cleanup()
    graph.fold_constants().cleanup()
    remove_nodes(graph, ["Squeeze", "Unsqueeze"])

    fuse_conv2d_bn_relu(graph, ["Pad", "Conv", "Mul", "Add", "Div", "Floor", "Clip"])

    fuse_fc(graph, ["Flatten", "MatMul", "Mul", "Add", "Div", "Floor", "Clip"])
    fuse_fc(graph, ["MatMul", "Add"])
    # Enrich the maxpool op with some attributes
    enrich_maxpool(graph)
    # save clean graph
    remove_nodes(graph, ["Flatten"])

    onnx_graph = gs.export_onnx(graph)
    onnx.save(onnx_graph, path / "GraphModule_cleaned.onnx")
    return export(graph, spike_template_dir, maupiti_template_dir, data_dir, spike_dir, maupiti_dir, -1, dist, calibration_dir)