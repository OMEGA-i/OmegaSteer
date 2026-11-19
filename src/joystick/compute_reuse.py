"""Diagnostic-only compute reuse, with no loss coefficients or state changes."""

import ast
import inspect
import textwrap

import torch


def compile_method(original, transform, extra=None):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    transform(tree)
    namespace = dict(original.__globals__)
    namespace.update(extra or {})
    exec(  # noqa: S102 -- transform only inspected methods from the pinned source
        compile(ast.fix_missing_locations(tree), inspect.getfile(original), "exec"),
        namespace,
    )
    return namespace[original.__name__]


def install(model):
    from motionbricks.tokenizer.models.motion_tokenizer import MotionTokenizerModel

    from .fsq_adapter import GroupedFSQ
    from .fsq_training import StableTokenizerModel

    if model.pose_net.motion_rep.name != "local":
        raise ValueError("FK reuse is verified only for the local SOMA tokenizer")

    def return_geometry(tree):
        returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return)]
        if (
            len(returns) != 1
            or not isinstance(returns[0].value, ast.Name)
            or returns[0].value.id != "losses"
        ):
            raise RuntimeError("Pinned upstream loss contract changed")
        returns[0].value = ast.Tuple(
            elts=[
                ast.Name(id="losses", ctx=ast.Load()),
                ast.Name(id="pred_joints_output", ctx=ast.Load()),
            ],
            ctx=ast.Load(),
        )

    base_loss = compile_method(MotionTokenizerModel.loss, return_geometry)

    def reuse_geometry(tree):
        count = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names == ["losses"]:
                node.targets = [
                    ast.Tuple(
                        elts=[
                            ast.Name(id="losses", ctx=ast.Store()),
                            ast.Name(id="geometry", ctx=ast.Store()),
                        ],
                        ctx=ast.Store(),
                    )
                ]
                node.value = ast.parse(
                    "base_loss(self, batch, pose_net_output, root_net_output)",
                    mode="eval",
                ).body
                count += 1
            elif names == ["actual"] and isinstance(node.value, ast.Subscript):
                node.value = ast.parse('geometry["posed_joints"]', mode="eval").body
                count += 1
        if count != 2:
            raise RuntimeError("Stable loss geometry contract changed")

    loss = compile_method(
        StableTokenizerModel.loss, reuse_geometry, {"base_loss": base_loss}
    )

    def direct_fsq(tree):
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "q"
        ]
        if len(calls) != 1:
            raise RuntimeError("FSQ adapter contract changed")
        # Wrapper computes two unused histograms. Keep identical FSQ operations,
        # moments regularization, outer health metrics and parameter layout.
        calls[0].func = ast.Attribute(
            value=ast.Name(id="q", ctx=ast.Load()), attr="fsq", ctx=ast.Load()
        )

    encode = compile_method(GroupedFSQ.encode, direct_fsq)
    model.__class__ = type("ReuseTokenizer", (type(model),), {"loss": loss})
    model.pose_net.quantizer.__class__ = type(
        "ReuseFSQ", (GroupedFSQ,), {"encode": encode}
    )


def check_gradient_health(parameters):
    """Same element and FP32-norm checks, one host synchronization, same errors.

    Deliberately retain each g.norm() reduction and clipping downstream; changing
    their summation order is not part of this optimization.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise FloatingPointError("No gradients reached the optimizer")
    elements_finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
    native_norm = torch.stack([g.norm() for g in grads]).norm()
    elements_ok, norm_ok = torch.stack(
        (elements_finite, torch.isfinite(native_norm))
    ).tolist()
    if not elements_ok:
        raise FloatingPointError("Nonfinite gradient; stopping without sanitizing")
    if not norm_ok:
        raise FloatingPointError(
            "Gradient norm overflow despite finite elements; native clipping would erase gradients. Stop before clipping/optimizer update."
        )
    return native_norm
