"""Cuts the GGUF decoders out of src/metal/qwen36.metal: python tests/metal_decoders.py OUTPUT"""
import pathlib
import sys

text = (pathlib.Path(__file__).parent.parent / "src" / "metal" / "qwen36.metal").read_text(encoding="utf-8")


def cut(start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


pathlib.Path(sys.argv[1]).write_text(
    cut("// ggml_quants.h's type ids", "struct q36_gq_args")
    + cut("inline float4 q36_gq_kv4", "// A row's dot product as the CPU's exact mode")
    + cut("// Weights 4 m .. 4 m + 3 of step q of the row at r", "// A lane's decoder of one weight row"),
    encoding="utf-8")
