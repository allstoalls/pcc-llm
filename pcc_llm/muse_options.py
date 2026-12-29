"""Common defaults for the Muse Metal inference entry points."""

import sys

DEFAULT_COMPILER = "pcc1"
DEFAULT_BATCH_SIZE = 64
DEFAULT_KV_DTYPE = "f16"


def add_inference_options(parser, *, engine=None):
    """Allow the chat benchmark to make --compiler and --strata exclusive."""
    (parser if engine is None else engine).add_argument(
        "--compiler", default=DEFAULT_COMPILER,
        help="pcc1, pcc0 or the path to a native compiler (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="prompt positions per chunk, 1..64 (default: %(default)s)")
    parser.add_argument("--kv-dtype", choices=("f32", "f16"), default=DEFAULT_KV_DTYPE,
                        help="KV cache precision (default: %(default)s)")


def compiler_command(name):
    if name == "pcc0":
        return [sys.executable, "-m", "pcc"]
    return [name]
