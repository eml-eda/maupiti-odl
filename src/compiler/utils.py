import onnx_graphsurgeon as gs
from typing import List, cast

def remove_nodes(graph: gs.Graph, node_ops_to_remove: List[str]):
    # Iterate over all nodes in the graph, matches Squeeze and Unsqueeze nodes
    # Squueze and Unsqueeze are removed, their inputs are directly connected to the next node
    for node in graph.nodes:
        node = cast(gs.Node, node)
        if node.op in node_ops_to_remove:
            inp_node = node.i()
            inp_node.outputs = node.outputs
            node.outputs.clear()
    graph.cleanup()  # Remove all disconnected nodes


def match_first_pattern(graph: gs.Graph, op_pattern: List[str], start_idx=0):
    # Dumbed down pattern matching, does not check in-depth the connections between nodes
    # It may fail with residual connections
    cursor = start_idx
    while cursor < len(graph.nodes):
        node = graph.nodes[cursor]
        node = cast(gs.Node, node)
        matching_idx = 0
        lookahead = cursor

        while (
            matching_idx < len(op_pattern)
            and lookahead < len(graph.nodes)
            and (
                (graph.nodes[lookahead].op == op_pattern[matching_idx])
                or graph.nodes[lookahead].op == "Constant"
            )
        ):
            # Ignore the constant nodes
            if graph.nodes[lookahead].op == "Constant":
                lookahead += 1
            else:
                lookahead += 1
                matching_idx += 1
        if matching_idx == len(op_pattern):
            # -1 to get the last node before the stopping match
            return (cursor, lookahead - 1)
        cursor = lookahead + 1
    return None


def match_all_pattern(graph: gs.Graph, op_pattern: List[str]):
    # Matches the pattern of nodes in the graph, returns the indices of the nodes
    cursor = 0
    matching_indices = []

    while cursor < len(graph.nodes):
        node = graph.nodes[cursor]
        node = cast(gs.Node, node)
        matching_idx = 0
        lookahead = cursor

        while (
            matching_idx < len(op_pattern)
            and lookahead < len(graph.nodes)
            and (
                (graph.nodes[lookahead].op == op_pattern[matching_idx])
                or graph.nodes[lookahead].op == "Constant"
            )
        ):
            # Ignore the constant nodes
            if graph.nodes[lookahead].op == "Constant":
                lookahead += 1
            else:
                print("Matching: ", graph.nodes[lookahead].op)
                lookahead += 1
                matching_idx += 1
        if matching_idx == len(op_pattern):
            matching_indices.append((cursor, lookahead))
            print("Pattern matched, indices: ", cursor, lookahead)
        elif cursor != lookahead:
            print("Pattern not matched")
        if (len(op_pattern) + len(matching_indices)) > len(graph.nodes):
            break
        cursor = lookahead + 1