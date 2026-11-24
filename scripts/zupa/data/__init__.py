"""Dataset ingest adapters: raw public releases -> the frozen data contract.

One module per source. Adapters normalize vendor-specific fields onto the shared
schema / landmark vocabulary; they do NOT contain model code. Perception models
live in `zupa.perception`, policies in `zupa.models`.
"""
