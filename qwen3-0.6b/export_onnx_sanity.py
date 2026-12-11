"""Phase 1/2: Export Qwen3-0.6B sanity graph (fastest HTP bring-up).

Topology: single fixed-shape graph, use_cache=False, host-side sliding window.
  input_ids [1, SEQ_LEN] (int64, left-padded prompt) -> logits [1, vocab_size] (fp32)

Export blockers handled per references/llm_genie.md:
  - monkey-patch transformers.masking_utils.find_packed_sequence_indices (aten::diff)
  - attention_mask=None  (avoids Cast(BOOL->FP16) HTP validateOpConfig 3110)
  - logits[:, -1:, :].squeeze(1)  (avoids dynamic Gather leak of graph input)
"""

import argparse
import os

import torch
import transformers

# --- Patch: aten::diff export blocker (must be before model load) ---
transformers.masking_utils.find_packed_sequence_indices = lambda *a, **kw: None

from transformers import AutoModelForCausalLM  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "qwen3-0.6b")


class SanityWrapper(torch.nn.Module):
    """use_cache=False forward; emit last-position logits only (fixed slice, no Gather)."""

    def __init__(self, model):
        super().__init__()
        self.model = model.eval()

    def forward(self, input_ids):
        outputs = self.model(input_ids=input_ids, attention_mask=None, use_cache=False)
        return outputs.logits[:, -1:, :].squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--out", default="qwen3-0.6b.onnx")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, attn_implementation="eager", dtype=torch.float32
    )
    model.eval()
    wrapper = SanityWrapper(model)

    seq_len = args.seq_len
    dummy_ids = torch.randint(0, 1000, (1, seq_len), dtype=torch.int64)

    # PyTorch baseline for cosine check
    with torch.no_grad():
        ref = wrapper(dummy_ids)
    print(f"[baseline] logits shape={tuple(ref.shape)} finite={torch.isfinite(ref).all().item()}")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids,),
            args.out,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes=None,
            opset_version=18,
            do_constant_folding=False,
            dynamo=False,
        )

    import glob

    import onnx

    # --- Consolidate spilled per-tensor external data into a single .data file ---
    m = onnx.load(args.out)  # loads external data referenced by relative path
    n_ext = sum(1 for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL)
    if n_ext:
        tmp_out = args.out + ".tmp"
        onnx.save_model(
            m, tmp_out,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=os.path.basename(args.out) + ".data",
            size_threshold=1024,  # bytes: everything larger goes external
            convert_attribute=False,
        )
        os.replace(tmp_out, args.out)
        # remove the spilled per-tensor files
        for f in glob.glob("model.model.*.weight") + glob.glob("model.*.weight") + glob.glob("lm_head*.weight"):
            os.remove(f)
        print(f"[consolidate] {n_ext} external tensors -> {os.path.basename(args.out)}.data")

    # checker on file path (in-memory serialize exceeds protobuf 2GB limit)
    onnx.checker.check_model(args.out)
    m = onnx.load(args.out, load_external_data=False)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"[export] OK -> {args.out} ({size_mb:.1f} MB), inputs: "
          f"{[(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]}, "
          f"outputs: {[(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}")

    # --- ONNX Runtime parity check vs PyTorch baseline ---
    import numpy as np

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input_ids": dummy_ids.numpy()})[0]
    ref_np = ref.numpy()
    cos = float(np.dot(ort_out.ravel(), ref_np.ravel()) / (np.linalg.norm(ort_out) * np.linalg.norm(ref_np)))
    print(f"[parity] onnxruntime vs pytorch cosine = {cos:.6f} (need >= 0.99)")
    assert cos >= 0.99, "ONNX parity check failed"


if __name__ == "__main__":
    main()