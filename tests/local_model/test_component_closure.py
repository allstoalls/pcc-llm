"""An external consumer finds the installed engine through ordinary PCC imports."""

from pathlib import Path

from pcc.driver import bootstrap_cache_identity
from pcc.frontends.python import pipeline_dependency_closure as closure
from pcc.kernel_ir.entry import prepare_gpu_kernels_for_source


def test_program_closure_uses_installed_package(tmp_path, monkeypatch, package_site):
    source = tmp_path / "consumer.py"
    source.write_text("from pcc_llm import engine\n", encoding="utf-8")
    monkeypatch.setenv("PCC_PACKAGE_SITE", str(package_site))
    sources, modules = closure._collect_relative_module_closure(str(source))
    seen = dict(zip(modules, sources, strict=True))
    closure._expand_required_native_builtin_providers(sources, modules, seen)
    package = package_site / "pcc_llm"
    assert {
        name: Path(path) for name, path in seen.items()
        if name == "pcc_llm" or name.startswith("pcc_llm.")
    } == {
        "pcc_llm": package / "__init__.py",
        "pcc_llm.attention_bias": package / "attention_bias.py",
        "pcc_llm.engine": package / "engine.py",
        "pcc_llm.grammar": package / "grammar.py",
        "pcc_llm.trace": package / "trace.py",
        "pcc_llm.llama2c": package / "llama2c.py",
        "pcc_llm.llama2c_tokenizer": package / "llama2c_tokenizer.py",
    }
    assert not any(name.startswith("pcc.kernel_ir") for name in modules)


def test_local_model_sources_are_outside_the_compiler_identity():
    root = bootstrap_cache_identity.repo_root()
    sources = bootstrap_cache_identity.bootstrap_source_files(root)
    assert root / "pcc/frontends/python/pipeline.py" in sources
    assert not any("pcc_llm" in path.relative_to(root).parts for path in sources)


def test_installed_engine_lowers_all_kernels_on_the_host(tmp_path, package_site):
    engine = package_site / "pcc_llm" / "engine.py"
    _, artifacts = prepare_gpu_kernels_for_source(
        engine.read_text(encoding="utf-8"), str(engine),
        backend="metal", artifact_dir=tmp_path,
    )
    assert {artifact.name for artifact in artifacts} == {
        "_embed", "_rmsnorm", "_matmul", "_rope", "_attention", "_add", "_swiglu",
    }
    for artifact in artifacts:
        assert artifact.metal_path.read_text(encoding="utf-8") == artifact.launch.source
