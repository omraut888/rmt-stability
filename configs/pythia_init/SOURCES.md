# Vendored sources for `scripts/init_scales.py`

These files are unmodified copies, made on 2026-11-20, of the sources that set the
initialization of the Pythia models. `scripts/init_scales.py` reads them to write
`results/extension/init_scales.json`. Its record lists the SHA-256 of each file.

| Here | Upstream | Commit |
|---|---|---|
| `pythia/pythia-<size>.yml` | EleutherAI/pythia, `models/<size>/pythia-<size>.yml` | `a19eecb807ec2c79a39ebf18108816e6ffffc1d5` |
| `gpt-neox-v1.0/init_functions.py` | EleutherAI/gpt-neox, `megatron/model/init_functions.py` | `v1.0` = `71df4d5017f9f4919566a11454fe3a507ffdc632` |
| `gpt-neox-v1.0/neox_args.py` | EleutherAI/gpt-neox, `megatron/neox_arguments/neox_args.py` | same |
| `gpt-neox-v1.0/transformer.py` | EleutherAI/gpt-neox, `megatron/model/transformer.py` | same |

GPT-NeoX `v1.0` is the version the Pythia README pins (`git checkout v1.0`). The README
also records that Pythia-6.9B and 12B "accidentially used a different initializaiton due to
not having the initialization value specified in the config file" (issue #135): their configs
set no init method, so the GPT-NeoX defaults apply.

Both repositories are released under the Apache License 2.0; the copyright headers are kept
in the Python files.
