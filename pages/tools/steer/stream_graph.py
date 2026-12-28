"""Expose start features/predicted states and lower non-WebGPU ops for pure GPU streaming."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference, TensorProto


def lower_for_pure_webgpu(model: onnx.ModelProto) -> dict[str, int]:
    """Lower ops lacking WebGPU EP kernels (Or, Mod, OneHot, ScatterElements, BOOL/INT64 Tile/Slice/Concat)."""
    graph = model.graph
    inf = shape_inference.infer_shapes(model, check_type=True, strict_mode=False, data_prop=True)
    types: dict[str, int] = {}
    shapes: dict[str, list[int | None]] = {}
    for vi in list(inf.graph.input) + list(inf.graph.value_info) + list(inf.graph.output):
        tt = vi.type.tensor_type
        types[vi.name] = tt.elem_type
        if tt.HasField("shape"):
            shapes[vi.name] = [d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim]

    const_arrays: dict[str, np.ndarray] = {}
    by_out = {o: n for n in graph.node for o in n.output}
    for init in graph.initializer:
        types[init.name] = init.data_type
        shapes[init.name] = list(init.dims)
        const_arrays[init.name] = numpy_helper.to_array(init)
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    types[n.output[0]] = a.t.data_type
                    shapes[n.output[0]] = list(arr.shape)
                    const_arrays[n.output[0]] = arr

    uid = 0

    def fresh(prefix: str) -> str:
        nonlocal uid
        uid += 1
        return f"__wgpu_{prefix}_{uid}"

    def add_const(arr: np.ndarray, prefix: str = "c") -> str:
        name = fresh(prefix)
        t = numpy_helper.from_array(arr, name)
        graph.initializer.append(t)
        types[name] = t.data_type
        shapes[name] = list(arr.shape)
        return name

    c_i64_0 = add_const(np.array(0, dtype=np.int64), "zero")
    c_i64_1 = add_const(np.array(1, dtype=np.int64), "one")
    c_i32_1 = add_const(np.array(1, dtype=np.int32), "one32")
    c_ax_0 = add_const(np.array([0], dtype=np.int64), "ax0")
    c_ax_1 = add_const(np.array([1], dtype=np.int64), "ax1")
    c_ax_m1 = add_const(np.array([-1], dtype=np.int64), "axm1")

    new_nodes: list[onnx.NodeProto] = []
    stats: dict[str, int] = {}

    def bump(k: str) -> None:
        stats[k] = stats.get(k, 0) + 1

    for n in graph.node:
        op = n.op_type

        # 1) Or(A, B) -> Cast(Add(Cast(A, INT32), Cast(B, INT32)), BOOL)
        if op == "Or":
            a32, b32, s32 = fresh("or_a"), fresh("or_b"), fresh("or_s")
            new_nodes.append(helper.make_node("Cast", [n.input[0]], [a32], name=a32, to=TensorProto.INT32))
            new_nodes.append(helper.make_node("Cast", [n.input[1]], [b32], name=b32, to=TensorProto.INT32))
            new_nodes.append(helper.make_node("Add", [a32, b32], [s32], name=s32))
            new_nodes.append(helper.make_node("Cast", [s32], list(n.output), name=fresh("or_o"), to=TensorProto.BOOL))
            bump("Or")
            continue

        # 2) Integer Mod(A, B) -> Sub(A, Mul(Div(A, B), B))
        if op == "Mod":
            fmod = next((a.i for a in n.attribute if a.name == "fmod"), 0)
            if fmod == 0 and types.get(n.input[0]) in (TensorProto.INT64, TensorProto.INT32):
                q, qm = fresh("mod_q"), fresh("mod_qm")
                new_nodes.append(helper.make_node("Div", [n.input[0], n.input[1]], [q], name=q))
                new_nodes.append(helper.make_node("Mul", [q, n.input[1]], [qm], name=qm))
                new_nodes.append(helper.make_node("Sub", [n.input[0], qm], list(n.output), name=fresh("mod_s")))
                bump("Mod")
                continue

        # 3) OneHot(indices, depth, values, axis=-1) -> Unsqueeze + Equal + Where
        if op == "OneHot":
            axis = next((a.i for a in n.attribute if a.name == "axis"), -1)
            depth_arr = const_arrays.get(n.input[1])
            vals_arr = const_arrays.get(n.input[2])
            if axis == -1 and depth_arr is not None and vals_arr is not None:
                depth = int(depth_arr.item())
                off_val, on_val = vals_arr.flatten()[0], vals_arr.flatten()[1]
                c_range = add_const(np.arange(depth, dtype=np.int64), "oh_rng")
                c_on = add_const(np.array(on_val, dtype=vals_arr.dtype), "oh_on")
                c_off = add_const(np.array(off_val, dtype=vals_arr.dtype), "oh_off")
                unsq, eq = fresh("oh_u"), fresh("oh_eq")
                new_nodes.append(helper.make_node("Unsqueeze", [n.input[0], c_ax_m1], [unsq], name=unsq))
                new_nodes.append(helper.make_node("Equal", [unsq, c_range], [eq], name=eq))
                new_nodes.append(helper.make_node("Where", [eq, c_on, c_off], list(n.output), name=fresh("oh_w")))
                bump("OneHot")
                continue

        # 4) Tile / Slice / Concat on BOOL or INT64 -> Cast(INT32) -> Op -> Cast(orig)
        if op in ("Tile", "Slice", "Concat"):
            dt = types.get(n.input[0])
            need_wrap = (dt == TensorProto.BOOL) or (op in ("Tile", "Slice") and dt == TensorProto.INT64)
            if need_wrap:
                if op == "Concat":
                    cast_ins = []
                    for x in n.input:
                        cx = fresh("cat_i32")
                        new_nodes.append(helper.make_node("Cast", [x], [cx], name=cx, to=TensorProto.INT32))
                        cast_ins.append(cx)
                    mid = fresh("cat_mid")
                    axis = next(a.i for a in n.attribute if a.name == "axis")
                    new_nodes.append(helper.make_node("Concat", cast_ins, [mid], name=mid, axis=axis))
                    new_nodes.append(helper.make_node("Cast", [mid], list(n.output), name=fresh("cat_o"), to=dt))
                else:
                    cx, mid = fresh(f"{op.lower()}_i32"), fresh(f"{op.lower()}_mid")
                    new_nodes.append(helper.make_node("Cast", [n.input[0]], [cx], name=cx, to=TensorProto.INT32))
                    new_nodes.append(helper.make_node(op, [cx, *n.input[1:]], [mid], name=mid))
                    new_nodes.append(helper.make_node("Cast", [mid], list(n.output), name=fresh(f"{op.lower()}_o"), to=dt))
                bump(f"{op}_{dt}")
                continue

        # 5) ScatterElements -> pure WebGPU Range / Equal / ReduceMax / Where
        if op == "ScatterElements":
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            data_name, idx_name, upd_name = n.input
            data_sh = shapes.get(data_name)
            upd_sh = shapes.get(upd_name)
            data_dt = types.get(data_name)
            rank = len(data_sh) if data_sh else None
            if rank is not None:
                norm_axis = axis if axis >= 0 else rank + axis
                base_init_name = n.name + "_indices"

                # Case A: assign_fixed_features_0..2 (axis=2, static feature columns)
                if norm_axis == 2 and rank == 3 and base_init_name in const_arrays and data_sh[2] is not None:
                    feat_ids = [int(v) for v in const_arrays[base_init_name].flatten()]
                    c_col_range = add_const(np.arange(data_sh[2], dtype=np.int64).reshape(1, 1, data_sh[2]), "col_rng")
                    c_ax2 = add_const(np.array([2], dtype=np.int64), "ax2")
                    cur = data_name
                    for col_pos, fid in enumerate(feat_ids):
                        c_fid = add_const(np.array([[[fid]]], dtype=np.int64), "fid")
                        c_s0 = add_const(np.array([col_pos], dtype=np.int64), "s0")
                        c_s1 = add_const(np.array([col_pos + 1], dtype=np.int64), "s1")
                        mask, u_slice = fresh("sc_m"), fresh("sc_u")
                        nxt = n.output[0] if col_pos == len(feat_ids) - 1 else fresh("sc_c")
                        new_nodes.append(helper.make_node("Equal", [c_col_range, c_fid], [mask], name=mask))
                        new_nodes.append(helper.make_node("Slice", [upd_name, c_s0, c_s1, c_ax2], [u_slice], name=u_slice))
                        new_nodes.append(helper.make_node("Where", [mask, u_slice, cur], [nxt], name=nxt))
                        cur = nxt
                    bump("ScatterElements_cols")
                    continue

                # Case B: axis=1, single index update along axis=1
                if norm_axis == 1 and rank in (2, 3) and upd_sh and upd_sh[1] == 1:
                    dim1_1d, dim1_sc, rng_1d, rng_nd, mask = (
                        fresh("sc_d1"), fresh("sc_ds"), fresh("sc_r1"), fresh("sc_rn"), fresh("sc_eq")
                    )
                    target_rng_shape = add_const(np.array([1, -1] if rank == 2 else [1, -1, 1], dtype=np.int64), "rsh")
                    new_nodes.append(helper.make_node("Shape", [data_name], [dim1_1d], name=dim1_1d, start=1, end=2))
                    new_nodes.append(helper.make_node("Squeeze", [dim1_1d, c_ax_0], [dim1_sc], name=dim1_sc))
                    new_nodes.append(helper.make_node("Range", [c_i64_0, dim1_sc, c_i64_1], [rng_1d], name=rng_1d))
                    new_nodes.append(helper.make_node("Reshape", [rng_1d, target_rng_shape], [rng_nd], name=rng_nd))
                    new_nodes.append(helper.make_node("Equal", [rng_nd, idx_name], [mask], name=mask))
                    if data_dt == TensorProto.BOOL:
                        u32, d32, w32 = fresh("sc_u32"), fresh("sc_d32"), fresh("sc_w32")
                        new_nodes.append(helper.make_node("Cast", [upd_name], [u32], name=u32, to=TensorProto.INT32))
                        new_nodes.append(helper.make_node("Cast", [data_name], [d32], name=d32, to=TensorProto.INT32))
                        new_nodes.append(helper.make_node("Where", [mask, u32, d32], [w32], name=w32))
                        new_nodes.append(helper.make_node("Cast", [w32], list(n.output), name=fresh("sc_wb"), to=TensorProto.BOOL))
                    else:
                        new_nodes.append(helper.make_node("Where", [mask, upd_name, data_name], list(n.output), name=fresh("sc_w")))
                    bump("ScatterElements_ax1")
                    continue

                # Case C: MaskGIT uniform-constant scatter along last axis (data=[1, 128], updates=Expand(scalar_const))
                upd_node = by_out.get(upd_name)
                if (
                    norm_axis == 1
                    and rank == 2
                    and data_sh[1] is not None
                    and upd_node is not None
                    and upd_node.op_type == "Expand"
                    and upd_node.input[0] in const_arrays
                    and const_arrays[upd_node.input[0]].size == 1
                ):
                    width = int(data_sh[1])
                    c_rng2d = add_const(np.arange(width, dtype=np.int64).reshape(1, 1, width), "mg_rng")
                    idx_u, eq, eq32, hit, mask = (
                        fresh("mg_iu"), fresh("mg_eq"), fresh("mg_e32"), fresh("mg_hit"), fresh("mg_m")
                    )
                    new_nodes.append(helper.make_node("Unsqueeze", [idx_name, c_ax_m1], [idx_u], name=idx_u))
                    new_nodes.append(helper.make_node("Equal", [idx_u, c_rng2d], [eq], name=eq))
                    new_nodes.append(helper.make_node("Cast", [eq], [eq32], name=eq32, to=TensorProto.INT32))
                    new_nodes.append(helper.make_node("ReduceMax", [eq32, c_ax_1], [hit], name=hit, keepdims=0))
                    new_nodes.append(helper.make_node("Equal", [hit, c_i32_1], [mask], name=mask))
                    new_nodes.append(helper.make_node("Where", [mask, upd_name, data_name], list(n.output), name=fresh("mg_w")))
                    bump("ScatterElements_maskgit")
                    continue

        new_nodes.append(n)

    del graph.node[:]
    graph.node.extend(new_nodes)
    return stats


directory = Path(sys.argv[1])
archive = directory / "steer.onnx.gz"
signature = directory / "signature.json"
spec = json.loads(signature.read_text())
if hashlib.sha256(archive.read_bytes()).hexdigest() != Path(__file__).with_name("browser.sha256").read_text().split()[0]:
    raise ValueError("Expected verified g1-webgpu-mixed-v1")
with gzip.open(archive) as f:
    model = onnx.load_model_from_string(f.read())
graph = model.graph
nodes = {n.name: n for n in graph.node}
for i, key, size in [(311, "history", 366), (312, "local_history", 365)]:
    node = nodes[f"/Constant_{i}"]
    seed = numpy_helper.to_array(node.attribute[0].t)
    assert seed.shape == (1, 4, size)
    spec[key] = seed.flatten().tolist()
    for consumer in graph.node:
        for j, name in enumerate(consumer.input):
            if name == node.output[0]:
                consumer.input[j] = key
    graph.node.remove(node)
    graph.input.append(helper.make_tensor_value_info(key, TensorProto.FLOAT, [1, 4, size]))
    spec["inputs"].append(key)
spec["forecast"] = nodes["/Slice_73"].output[0]
graph.output.append(helper.make_tensor_value_info(spec["forecast"], TensorProto.FLOAT, [1, 60, 366]))
spec["outputs"].append(spec["forecast"])
lower_for_pure_webgpu(model)
onnx.checker.check_model(model)
with gzip.GzipFile(str(archive), "wb", compresslevel=1, mtime=0) as out:
    out.write(model.SerializeToString())
signature.write_text(json.dumps(spec))
