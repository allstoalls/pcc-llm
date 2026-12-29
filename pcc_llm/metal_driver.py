"""Common build path for standalone PCC Metal device processes."""

import subprocess
from pathlib import Path


def build_driver(directory, model, compiler):
    from pcc.backend.macho_exec import link_executable
    from pcc.backend.owned_object_emit import emit_owned_object
    from pcc.frontends.python import pipeline
    from pcc.gpu_runtime import metal_device, metal_host

    root = Path(directory).resolve()
    root.mkdir(exist_ok=True, parents=True)
    source = root / f"{model}_runner.py"
    ir = root / f"{model}_runner.ll"
    binary = root / f"{model}-runner"
    # PCC's raw-pointer runtime functions are local to the freestanding
    # compilation unit. Add a second process entry beside its packet entry.
    runtime = Path(metal_device.__file__).read_text()
    driver = Path(__file__).with_name(f"{model}_device.py").read_text()
    metrics = "from pcc.unsafe import darwin_current_rss_bytes, darwin_peak_rss_bytes\n\n"
    source.write_text(runtime + "\n\n" + metrics + driver[driver.index("@c_abi_export("):])
    if compiler is None:
        pipeline.compile_python(str(source), str(ir), emit_llvm_only=True,
                                python_library=True, backend="self", target_triple=metal_host.TARGET)
    else:
        if not isinstance(compiler, (list, tuple)) or not compiler:
            raise ValueError("expected a PCC command")
        ir.unlink(missing_ok=True)
        subprocess.run([*compiler, "--no-cache", "--backend=self", "--python-library",
                        "--target", metal_host.TARGET, f"--emit-llvm={ir}", str(source)],
                       check=True, timeout=120)
    obj = emit_owned_object(ir.read_text(), metal_host.TARGET)
    binary.write_bytes(link_executable([obj], entry=f"_{model}_main", identifier=f"pcc-{model}".encode()))
    binary.chmod(0o755)
    return binary
