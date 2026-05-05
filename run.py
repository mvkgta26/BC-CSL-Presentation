#!/usr/bin/env cs_python
"""
run.py 
"""

import argparse
import json
import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)

# ------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Betweenness centrality on Cerebras CSL")
parser.add_argument("--name",       required=True, help="Compile output directory")
parser.add_argument("--cmaddr",     default=None,  help="IP:port for CS system")
parser.add_argument("--undirected", action="store_true",
                    help="Divide final BC values by 2 (undirected graph)")
args = parser.parse_args()




# ------------------------------------------------------------------
# Load compile metadata
# ---------------------------------------------------------------------------
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    meta = json.load(f)

params           = meta["params"]
P                = int(params["P"])
V                = int(params["VERTICES_PER_PE"])
B                = int(params["BATCH_SIZE"])
MAX_LOCAL_EDGES  = int(params["MAX_LOCAL_EDGES"])
MAX_REMOTE_EDGES = int(params["MAX_REMOTE_EDGES"])

# Echo the compile-time params so you can confirm run.py is talking to the right binary.
# print(f"[DBG] params: P={P} V={V} B={B} MAX_LOCAL_EDGES={MAX_LOCAL_EDGES} MAX_REMOTE_EDGES={MAX_REMOTE_EDGES}")



# ------------------------------------------------------------------
# Graph definition (CSR format): Custom graph
# ---------------------------------------------------------------------------

# Example 1: 25-vertex path graph  0--1--2--...--24  (undirected)
# Expected BC (undirected): BC[v] = v * (N - 1 - v)
# N_test = 25
# row_ptr = [0]
# col_idx = []
# for v in range(N_test):
#     if v > 0:
#         col_idx.append(v - 1)
#     if v < N_test - 1:
#         col_idx.append(v + 1)
#     row_ptr.append(len(col_idx))
# row_ptr_full = np.array(row_ptr, dtype=np.int32)
# col_idx_full = np.array(col_idx, dtype=np.int32)

# Example 2: 4-vertex cycle graph  0--1--2--3--0  (undirected)
# Expected BC (undirected): [0.5, 0.5, 0.5, 0.5]
# row_ptr_full = np.array([0, 2, 4, 6, 8], dtype=np.int32)
# col_idx_full = np.array([1, 3, 0, 2, 1, 3, 2, 0], dtype=np.int32)

# Example 3: small 6-vertex graph (undirected) — useful for hand-tracing.

#
# Edges (undirected): 0-1, 1-2, 1-3, 2-3, 3-4, 4-5
# Adjacency:
#   0: [1]
#   1: [0, 2, 3]
#   2: [1, 3]
#   3: [1, 2, 4]
#   4: [3, 5]
#   5: [4]
row_ptr_full = np.array([0, 1, 4, 6, 9, 11, 12], dtype=np.int32)
col_idx_full = np.array([1, 0, 2, 3, 1, 3, 1, 2, 4, 3, 5, 4], dtype=np.int32)

N = len(row_ptr_full) - 1

# Print graph dimensions before partitioning to sanity-check the loaded CSR.
# print(f"[DBG] graph: N={N}  total_edges={int(row_ptr_full[-1])}")



# ------------------------------------------------------------------
# Edge-balanced + adjacency-clean partitioning
# ---------------------------------------------------------------------------
# Adjacency constraint (REQUIRED):
#   Every cross-PE edge must connect vertices in PEs that differ by <= 1.
#   I.e. no edge may "skip" a PE. The device-side multi-hop relay path
#   (net_*_relay_word in pe.csl) has known correctness issues — flush traffic
#   and relay traffic share the same outbound color, and the fabric router
#   interleaves them, desynchronising the receiver's packet parser. So for
#   correctness today, only nearest-neighbor PE traffic is supported.
#
# Strategy:
#   Greedy left-to-right. At each step, pick the boundary that edge-balances,
#   but extend it forward as needed to absorb the previous PE's longest edge
#   reach (so no edge from PE p-2 lands in PE p or later). Raise a clear
#   actionable error if no contiguous adjacency-clean partition exists at
#   the chosen P.
def edge_balanced_partition(row_ptr, col_idx, num_pes):
    """ Partition N vertices into num_pes contiguous groups.

    Goals (in priority order):
        1. Adjacency-clean: no edge skips a PE.
      2. Edge-balanced: each PE owns roughly the same number of edges.
    """
    n = len(row_ptr) - 1
    assert n >= num_pes, f"Need at least as many vertices ({n}) as PEs ({num_pes})"
    total_edges = int(row_ptr[-1])

    max_nbr = np.full(n, -1, dtype=np.int32)        # max_nbr[u] = max neighbor id of vertex u (or -1 if isolated)
    for u in range(n):
        nbrs = col_idx[row_ptr[u]:row_ptr[u + 1]]
        if len(nbrs) > 0:
            max_nbr[u] = int(nbrs.max())

    bounds = np.zeros(num_pes + 1, dtype=np.int32)      # bounds array defines what vertices each PE owns. bounds[p] ... bounds[p+1]-1 are the vertices assigned to PE p
    bounds[-1] = n

    # Iterate all the PEs and form the bounds[] array. Choose vertices so that each PE has around total_edges/num_pes edges,
    # subject to the adjacency-clean constraint (no edge skips over a PE).
    for p in range(1, num_pes):
        target = p * total_edges / num_pes      # The approx edge number that PE p should start at in row_ptr. Numbers in row_ptr[] are edge numbers; the indices (into row_ptr) are vertex numbers.
        idx = int(np.searchsorted(row_ptr, target))     # Find the vertex index where target can be inserted into sorted row_ptr without breaking its order. This index is also the proposed vertex boundary.

        # Upper cap on idx/vertex number
        idx = max(idx, int(bounds[p - 1]) + 1)      # idx is the proposed next partition boundary (a vertex). Ensure it is at least bounds[p-1]+1; all earlier vertices are already assigned to PE p-1.

        # Make sure the node in any PE has neighbors only in adjacent PEs
        if p >= 2:
            prev_start = int(bounds[p - 2])
            prev_end   = int(bounds[p - 1])
            if prev_end > prev_start:
                prev_reach = int(max_nbr[prev_start:prev_end].max())    # Maximum neighbor node that the nodes in the previous PE p-2 reach to 
                
                # Check if any node from PE p-2 reaches to any node in P-1 or after
                # If any nodes in P-2 reaches beyond P-1, then stretch P-1 to include that node too, so that a PE will not communicate more than a hop
                if prev_reach >= prev_end:                              # only matters if reach extends past PE p-1's start
                    idx = max(idx, prev_reach + 1)  

        # Lower cap on idx/vertex number
        # Ensure idx does not exceed a limit: all following PEs must each get at least one vertex.
        # PEs still to be filled: p, p+1, ..., num_pes-1 = (num_pes-p) total. Each needs >= 1 vertex.
        # Vertices remaining from idx onwards: n - idx. So n - idx >= num_pes - p  =>  idx <= n - (num_pes - p)
        upper = n - (num_pes - p)
        if idx > upper:
            raise ValueError(
                f"Cannot partition graph adjacency-clean at P={num_pes}. "
                f"Try a smaller P."
            )
        bounds[p] = idx

    # _verify_adjacency_clean(bounds, row_ptr, col_idx, num_pes)
    return bounds


# def _verify_adjacency_clean(bounds, row_ptr, col_idx, num_pes):
#     """Sanity check: confirm no edge connects non-adjacent PEs."""
#     n = len(row_ptr) - 1
#     def owner(v):
#         return int(np.searchsorted(bounds[1:], v, side='right'))
#     for u in range(n):
#         u_pe = owner(u)
#         for v_raw in col_idx[row_ptr[u]:row_ptr[u + 1]]:
#             v = int(v_raw)
#             v_pe = owner(v)
#             if abs(u_pe - v_pe) > 1:
#                 raise ValueError(
#                     f"Partition not adjacency-clean: edge ({u}, {v}) "
#                     f"crosses PE {u_pe} <-> PE {v_pe} (must differ by <= 1). "
#                     f"This indicates a bug in edge_balanced_partition; "
#                     f"please report with the input graph."
#                 )

partition_bounds = edge_balanced_partition(row_ptr_full, col_idx_full, P)
pe_num_verts = np.diff(partition_bounds)    # Subtract partiton_bounds[i+1] - partition_bounds[i], store it in pe_num_verts[i]. pe_num_verts[i] is number of vertices assigned to PE 'i'

V_max = int(np.max(pe_num_verts))   # Maximum number of vertices assinged to a PE

print(f"Edge-balanced partition: bounds={partition_bounds.tolist()}, "
      f"verts/PE={pe_num_verts.tolist()}", flush=True)

# Per-PE edge counts to verify the partition is actually edge-balanced (not just vertex-balanced).
# edges_per_pe = [int(row_ptr_full[partition_bounds[p+1]] - row_ptr_full[partition_bounds[p]]) for p in range(P)]
# print(f"[DBG] edges/PE={edges_per_pe}  total={sum(edges_per_pe)}")

assert V_max <= V, (
    f"Edge-balanced partition needs VERTICES_PER_PE >= {V_max}, "
    f"but compiled with {V}. Recompile with VERTICES_PER_PE:{V_max}"
)



# ------------------------------------------------------------------
# Helper: find which PE owns a global vertex
# ---------------------------------------------------------------------------
def find_owner(w):
    return int(np.searchsorted(partition_bounds[1:], w, side='right'))

# ------------------------------------------------------------------
# Precompute per-PE data structures
# Returns a dict mapping each PE number p to:
#   local_row_ptr : re-zeroed CSR row pointers for PE p's vertices
#    local_col_idx   : global neighbor IDs for PE p's edges
#   succ_ids    : remote PE x-coords this PE sends sigma TO
#   pred_ids : remote PE x-coords this PE receives sigma FROM
#   remote_nbr_idx  : slot index in recv buffer for each remote edge
# ---------------------------------------------------------------------------
def build_pe_data(p):
    start_v = int(partition_bounds[p])
    end_v   = int(partition_bounds[p + 1])
    num_vertices_for_p = end_v - start_v

    # Create local row ptr and col ptr array for each of the PEs
    local_row_ptr = (row_ptr_full[start_v:end_v + 1] - row_ptr_full[start_v]).astype(np.int32)      # Offset all the elements with row_ptr_full[start_v], so that the row_ptrs start from 0, for this local array.
    local_col_idx = col_idx_full[row_ptr_full[start_v]:row_ptr_full[end_v]].astype(np.int32)
    num_edges_p = len(local_col_idx)

    # ** Identify remote successor PEs **
    # A remote successor PE is one that owns a vertex w that is a neighbor of
    # one of PE p's local vertices. PE p will need to send sigma values to it.
    succ_set = set()  # set of remote PE IDs that PE p sends sigma to
    for w in local_col_idx:  # iterate all out-neighbors of PE p's vertices
        owner = find_owner(w)
        if owner != p:  # w lives on a different PE — that PE is a successor
            succ_set.add(owner)
    succ_ids = sorted(succ_set)  # convert to sorted list

    # ** Identify remote predecessor PEs **
    # A remote predecessor PE is one that has an edge pointing INTO one of PE p's
    # vertices. PE p will receive delta values from it during the reverse pass.
    pred_set = set()  # set of remote PE IDs that send delta to PE p
    for q in range(P):  # iterate all other PEs
        if q == p:
            continue
        # Get the col_idx slice for PE q
        q_start = int(partition_bounds[q])
        q_end   = int(partition_bounds[q + 1])
        q_ci    = col_idx_full[row_ptr_full[q_start]:row_ptr_full[q_end]]
        # If any of PE q's out-neighbors falls in PE p's vertex range, q is a pred
        for w in q_ci:
            if start_v <= w < end_v:
                pred_set.add(q)
                break
    pred_ids = sorted(pred_set)  # convert to sorted list

    # ** Build remote_nbr_idx **
    # For each edge e in local_col_idx, if the neighbor w is remote, assign it
    # a slot index in the recv buffer (recv_sigma_w / recv_delta_w).
    #   - w is local  → leave remote_nbr_idx[e] = -1 (skip)
    #   - w is remote, first time seen → assign next slot (0, 1, 2, ...)
    #   - w is remote, seen before     → reuse its existing slot
    remote_nbr_map = {}  # global vertex id w -> recv buffer slot
    slot_counter   = 0
    remote_nbr_idx = np.full(num_edges_p, -1, dtype=np.int32)
    for e, w in enumerate(local_col_idx):  # e = edge index, w = global neighbor id
        owner = find_owner(w)
        if owner != p:  # w is on a different PE
            if w not in remote_nbr_map:  # first time seeing this remote vertex
                remote_nbr_map[w] = slot_counter
                slot_counter += 1
            remote_nbr_idx[e] = remote_nbr_map[w]  # slot assigned to remote vertex w

    # Full per-PE topology: vertex range, edge count, remote successors/predecessors, distinct remote-neighbor slots.
    # print(f"[DBG] build_pe_data PE {p}: verts=[{start_v},{end_v})  edges={num_edges_p}  succ={succ_ids}  pred={pred_ids}  remote_nbrs={slot_counter}")

    return {
        "local_row_ptr":   local_row_ptr,
        "local_col_idx":   local_col_idx,
        "succ_ids":        np.array(succ_ids, dtype=np.int32),
        "pred_ids":        np.array(pred_ids, dtype=np.int32),
        "remote_nbr_idx":  remote_nbr_idx,
        "num_remote_nbrs": slot_counter,
        "num_vertices":    num_vertices_for_p,
    }

pe_data = [build_pe_data(p) for p in range(P)]

# Headroom check vs. compile-time caps; lets you tighten MAX_LOCAL_EDGES / MAX_REMOTE_EDGES on the next compile.
# for p, d in enumerate(pe_data):
#     print(f"[DBG] PE {p} util: local_edges={len(d['local_col_idx'])}/{MAX_LOCAL_EDGES}  remote_nbrs={d['num_remote_nbrs']}/{MAX_REMOTE_EDGES}")

for p, d in enumerate(pe_data):
    num_edges_p = len(d["local_col_idx"])
    assert num_edges_p <= MAX_LOCAL_EDGES, \
        f"PE {p}: local edges {num_edges_p} > MAX_LOCAL_EDGES {MAX_LOCAL_EDGES}"
    assert d["num_remote_nbrs"] <= MAX_REMOTE_EDGES, \
        f"PE {p}: remote neighbors {d['num_remote_nbrs']} > MAX_REMOTE_EDGES {MAX_REMOTE_EDGES}"

# ------------------------------------------------------------------
# Initialize  runtime
# ---------------------------------------------------------------------------
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)

# Confirm whether we're talking to the simulator or live hardware.
# print(f"[DBG] runtime: {'HARDWARE @ ' + args.cmaddr if args.cmaddr else 'SIMULATOR (simfabric)'}")

sym_pe_base_id        = runner.get_id("pe_base_id")
sym_pe_num_vertices   = runner.get_id("pe_num_vertices")
sym_partition_bounds  = runner.get_id("partition_bounds")
sym_row_ptr           = runner.get_id("row_ptr")
sym_col_idx           = runner.get_id("col_idx")
sym_remote_succ_ids   = runner.get_id("remote_succ_ids")
sym_remote_succ_count = runner.get_id("remote_succ_count")
sym_remote_pred_ids   = runner.get_id("remote_pred_ids")
sym_remote_pred_count = runner.get_id("remote_pred_count")
sym_remote_nbr_idx    = runner.get_id("remote_nbr_idx")
sym_src_ids           = runner.get_id("src_ids")
sym_bc                = runner.get_id("bc")

runner.load()
runner.run()




# ------------------------------------------------------------------
# Helpers: Host-to-device (H2D) and device-to-host (D2H) memcpy wrappers
# ---------------------------------------------------------------------------

# Copy 'count' elements from host array 'data' to device symbol at PE (px, 0)
def h2d_pe(symbol, px, data, count, dtype=MemcpyDataType.MEMCPY_32BIT):
    runner.memcpy_h2d(
        symbol, data.flatten()[:count], px, 0, 1, 1, count,
        streaming=False, order=MemcpyOrder.ROW_MAJOR,
        data_type=dtype, nonblock=False,
    )

# Copy 'count_per_pe' elements to every PE in the rectangle (P, 1).
#   'data' must have shape P * count_per_pe (tiled across PEs).
def h2d_all(symbol, data, count_per_pe, dtype=MemcpyDataType.MEMCPY_32BIT):
    runner.memcpy_h2d(
        symbol, data.flatten(), 0, 0, P, 1, count_per_pe,
        streaming=False, order=MemcpyOrder.ROW_MAJOR,
        data_type=dtype, nonblock=False,
    )

# Copy 'count_per_pe' elements from every PE in the rectangle (P, 1) to host.
# Returns a flat array of length P * count_per_pe.
def d2h_all(symbol, count_per_pe, dtype=MemcpyDataType.MEMCPY_32BIT):
    buf = np.zeros(P * count_per_pe, dtype=np.float32)
    runner.memcpy_d2h(
        buf, symbol, 0, 0, P, 1, count_per_pe,
        streaming=False, order=MemcpyOrder.ROW_MAJOR,
        data_type=dtype, nonblock=False,
    )
    return buf

# ------------------------------------------------------------------
# Upload partition info + graph topology
# ---------------------------------------------------------------------------
pb_tiled = np.tile(partition_bounds, P)
h2d_all(sym_partition_bounds, pb_tiled, P + 1)

for p in range(P):
    d  = pe_data[p]
    nv = d["num_vertices"]

    # Upload this PE's base vertex id and vertex count
    h2d_pe(sym_pe_base_id,      p, np.array([int(partition_bounds[p])], dtype=np.int32), 1)
    h2d_pe(sym_pe_num_vertices, p, np.array([nv], dtype=np.int32), 1)

    # Upload local row pointers, padded to V+1 elements.
    # Trailing entries are filled with the last real value (edge count stays correct
    # for unused vertex slots that pe.csl may still iterate over).
    rp_padded = np.zeros(V + 1, dtype=np.int32)
    real_rp   = d["local_row_ptr"]
    rp_padded[:len(real_rp)] = real_rp
    if len(real_rp) < V + 1:
        rp_padded[len(real_rp):] = real_rp[-1]
    h2d_pe(sym_row_ptr, p, rp_padded, V + 1)

    # Upload local col_idx (global neighbor IDs), padded to MAX_LOCAL_EDGES
    ci_padded = np.zeros(MAX_LOCAL_EDGES, dtype=np.int32)
    ci_padded[:len(d["local_col_idx"])] = d["local_col_idx"]
    h2d_pe(sym_col_idx, p, ci_padded, MAX_LOCAL_EDGES)

    # Upload remote successor PE IDs and their count
    succ_padded = np.zeros(P, dtype=np.int32)
    succ_padded[:len(d["succ_ids"])] = d["succ_ids"]
    h2d_pe(sym_remote_succ_ids,   p, succ_padded,                                      P)
    h2d_pe(sym_remote_succ_count, p, np.array([len(d["succ_ids"])], dtype=np.int32),   1)

    # Upload remote predecessor PE IDs and their count
    pred_padded = np.zeros(P, dtype=np.int32)
    pred_padded[:len(d["pred_ids"])] = d["pred_ids"]
    h2d_pe(sym_remote_pred_ids,   p, pred_padded,                                      P)
    h2d_pe(sym_remote_pred_count, p, np.array([len(d["pred_ids"])], dtype=np.int32),   1)

    # Upload remote_nbr_idx: for each local edge e, its recv-buffer slot (-1 if local)
    rnbr_padded = np.zeros(MAX_LOCAL_EDGES, dtype=np.int32)
    rnbr_padded[:len(d["remote_nbr_idx"])] = d["remote_nbr_idx"]
    h2d_pe(sym_remote_nbr_idx, p, rnbr_padded, MAX_LOCAL_EDGES)

    print(f"  PE {p}: base={partition_bounds[p]}, nv={nv}, "
          f"edges={len(d['local_col_idx'])}, "
          f"succ={d['succ_ids'].tolist()}, pred={d['pred_ids'].tolist()}", flush=True)

print(f"Graph topology uploaded to {P} PEs.", flush=True)

# Print which PE owns each global vertex - useful when cross-referencing TX/RX logs from pe.csl.
# owners = [find_owner(v) for v in range(N)]
# print(f"[DBG] vertex->PE map: {owners}")

# ------------------------------------------------------------------
# Host-driven batching: run_init once, then run_batch per batch
# ---------------------------------------------------------------------------
print("Initializing BC...", flush=True)
runner.launch("run_init", nonblock=False)

# Iterate over batches of B source vertices. Each batch runs BFS from B sources
# in parallel across all PEs. The last batch may have fewer than B real sources
# and is padded with -1 (invalid vertex id) so pe.csl ignores those slots.
num_batches = (N + B - 1) // B
for batch_idx in range(num_batches):
    batch_start = batch_idx * B
    # Build the src_ids for this batch: consecutive vertex IDs starting from batch_start
    src_batch = np.arange(batch_start, min(batch_start + B, N), dtype=np.int32)
    if len(src_batch) < B:
        # Pad with -1 (not a valid vertex). pe.csl's init_batch only initializes
        # a BFS source if (src >= pe_base_id[0] and src < pe_base_id[0] + pe_num_vertices[0]),
        # which is false for -1, so padded slots contribute nothing to bc[].
        src_batch = np.concatenate([src_batch, np.full(B - len(src_batch), -1, dtype=np.int32)])
    src_tiled = np.tile(src_batch, P)
    # Show the source IDs in this batch and which PE owns each (handy when correlating with PH_REV / accumulate_delta logs).
    # print(f"[DBG] batch {batch_idx}: src_batch={src_batch.tolist()}  owners={[find_owner(int(s)) if s >= 0 else -1 for s in src_batch]}")
    h2d_all(sym_src_ids, src_tiled, B)
    runner.launch("run_batch", nonblock=False)
    print(f"  Batch {batch_idx+1}/{num_batches} done (sources {batch_start}..{min(batch_start+B,N)-1})", flush=True)

print("All sources processed.", flush=True)




# ------------------------------------------------------------------
# Collect bc[] from all PEs — reassemble using partition_bounds
# ---------------------------------------------------------------------------
bc_flat = d2h_all(sym_bc, V)
# Raw per-PE bc[] block (length V each, including padded tail slots) before reassembly.
# print(f"[DBG] bc_flat raw (V={V} per PE): {bc_flat.tolist()}")

bc_result = np.zeros(N, dtype=np.float32)
for p in range(P):
    start_v = int(partition_bounds[p])
    end_v   = int(partition_bounds[p + 1])
    nv      = end_v - start_v
    bc_result[start_v:end_v] = bc_flat[p * V : p * V + nv]

if args.undirected:
    bc_result /= 2.0

# ------------------------------------------------------------------
# Stop runtime
# ---------------------------------------------------------------------------
runner.stop()

# ------------------------------------------------------------------
# Print results
# ---------------------------------------------------------------------------
print("\nBetweenness Centrality:")
for v in range(N):
    print(f"  vertex {v}: {bc_result[v]:.4f}")

# ------------------------------------------------------------------
# Sequential Brandes' algorithm (reference implementation)
# ---------------------------------------------------------------------------
# Serial Brandes' BC. For each source s:
#   1. Forward BFS from s, recording predecessors and shortest-path counts sigma.
#    2. Reverse    accumulation: delta[v] = sum over successors w of
#      (sigma[v]/sigma[w]) * (1 + delta[w]).
#   3.     For each v != s: BC[v] += delta[v].
# This is exactly what the CSL device code computes in parallel, just done
# serially here for verification
def brandes_bc(num_vertices, rp, ci, undirected=False):
    bc = np.zeros(num_vertices, dtype=np.float64)
    for s in range(num_vertices):
        stack = []
        preds = [[] for _ in range(num_vertices)]
        sigma = np.zeros(num_vertices, dtype=np.int64)
        sigma[s] = 1
        dist = np.full(num_vertices, -1, dtype=np.int64)
        dist[s] = 0

        queue = [s]
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            stack.append(v)
            for w in ci[rp[v]:rp[v + 1]]:
                if dist[w] < 0:
                    queue.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)

        delta = np.zeros(num_vertices, dtype=np.float64)
        while stack:
            w = stack.pop()
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                bc[w] += delta[w]

    if undirected:
        bc /= 2.0
    return bc.astype(np.float32)

print("\nRunning sequential Brandes' algorithm for cross-check...", flush=True)
bc_ref = brandes_bc(N, row_ptr_full, col_idx_full, undirected=args.undirected)

# ------------------------------------------------------------------
# Verification with Serial: CSL parallel vs sequential Brandes
# ---------------------------------------------------------------------------
for v in range(N):
    print(f"  vertex {v}: CSL={bc_result[v]:.4f}  Brandes={bc_ref[v]:.4f}")

if np.allclose(bc_result, bc_ref, atol=1e-3):
    print("\nCross-check PASSED! ")
else:
    print("\nCross-check FAILED")

# Per-vertex absolute error vs. the serial Brandes reference exposes which vertices drifted when the cross-check fails.
# diff = np.abs(bc_result - bc_ref)
# print(f"[DBG] |csl - brandes|: max={diff.max():.6f}  mean={diff.mean():.6f}  worst_v={int(np.argmax(diff))}")
