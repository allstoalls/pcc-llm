"""Common defaults for the Muse Metal inference entry points."""

import sys

DEFAULT_COMPILER = "pcc1"
DEFAULT_BATCH_SIZE = 64
DEFAULT_KV_DTYPE = "f16"


def add_inference_options(parser, *, engine=None, flash=False):
    """Allow the chat benchmark to make --compiler and --strata exclusive."""
    compiler_help = "pcc1, pcc0 or the path to a native compiler (default: %(default)s)"
    if flash:
        compiler_help = "Muse accepts " + compiler_help + ". Flash and Qwen4 require pcc1."
    (parser if engine is None else engine).add_argument(
        "--compiler", default=DEFAULT_COMPILER, help=compiler_help,
    )
    batch_help = ("prompt positions per chunk (Muse 1..64, Flash 1..4096, Qwen4 1..256)"
                  if flash else "prompt positions per chunk, 1..64 (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help=batch_help)
    parser.add_argument("--kv-dtype", choices=("f32", "f16"), default=DEFAULT_KV_DTYPE,
                        help="Muse KV cache precision (default f16)")


def compiler_command(name):
    if name == "pcc0":
        return [sys.executable, "-m", "pcc"]
    return [name]
