"""Local-model mode: model files, their oracles and the engine.

See PCC's docs/design/pcc-local-model-architecture.md, L2 and L3. ``llama2c`` is
llama2.c's checkpoint layout, ``llama2c_tokenizer`` its tokenizer (M5, E6),
``llama2c_oracle`` the binary32 oracle of a model stored in it (M5, E3) and
``engine`` runs that model with ``@gpu.kernel`` code (M5, E4).
"""
