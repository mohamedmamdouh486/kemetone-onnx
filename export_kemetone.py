"""Export KemeTone (Egyptian Arabic, Apache-2.0) to ONNX + int8, memory-lean.

Runs on a stock GitHub Actions ubuntu runner (7 GB RAM). Never loads two copies
of the model at once and frees the checkpoint right after the weights are applied.
"""
import gc, json, os, sys, time
import numpy as np
import torch

OUT = os.environ.get("OUT_DIR", "out")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)
torch.set_grad_enabled(False)

from huggingface_hub import hf_hub_download
from kokoro import KModel

REPO = "Rabe3/kemetone"
cfg = hf_hub_download(REPO, "config.json")
ckpt = hf_hub_download(REPO, "kemetone.pth")
voice_path = hf_hub_download(REPO, "voices/kemetone.pt")

def conv(sd):
    out = {}
    for k, v in sd.items():
        k = k.replace(".parametrizations.weight.original0", ".weight_g")
        k = k.replace(".parametrizations.weight.original1", ".weight_v")
        out[k] = v
    return out

model = KModel(repo_id=REPO, config=cfg, model=ckpt, disable_complex=True).eval()
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
for key, st in sd.items():
    getattr(model, key).load_state_dict(conv(st), strict=False)
del sd
gc.collect()

class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, ids, style, speed):
        return self.m(ids, style, speed, return_output=True).audio.unsqueeze(0)

w = Wrap(model).eval()
ids = torch.randint(0, 100, (1, 16), dtype=torch.long)
style = torch.randn(1, 256)
speed = torch.tensor(1.0)

onnx_path = os.path.join(OUT, "kemetone.onnx")
t0 = time.time()
torch.onnx.export(
    w, (ids, style, speed), onnx_path,
    input_names=["ids", "style", "speed"], output_names=["audio"],
    dynamic_axes={"ids": {1: "n"}, "audio": {2: "t"}},
    opset_version=17, do_constant_folding=False, dynamo=False,
)
print("exported", round(os.path.getsize(onnx_path) / 1048576, 1), "MB in", round(time.time() - t0), "s")

# quantize
from onnxruntime.quantization import quantize_dynamic, QuantType
q_path = os.path.join(OUT, "kemetone.int8.onnx")
quantize_dynamic(onnx_path, q_path, weight_type=QuantType.QInt8)
print("quantized", round(os.path.getsize(q_path) / 1048576, 1), "MB")

# verify: run both and compare
import onnxruntime as ort
so = ort.InferenceSession(q_path, providers=["CPUExecutionProvider"])
a = so.run(None, {"ids": ids.numpy(), "style": style.numpy(), "speed": speed.numpy()})[0]
print("onnx out", a.shape, "finite", bool(np.isfinite(a).all()))
with torch.no_grad():
    ref = w(ids, style, speed).numpy()
n = min(ref.shape[-1], a.shape[-1])
r = np.corrcoef(ref[0, 0, :n], a[0, 0, :n])[0, 1]
print("correlation with pytorch: %.3f" % r)
