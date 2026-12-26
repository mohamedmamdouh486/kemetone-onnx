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
    """Export the token path, not KModel.forward: forward() takes a phoneme STRING,
    so passing a tensor there silently drops the text and the graph loses its ids input."""
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, ids, style, speed):
        audio, _ = self.m.forward_with_tokens(ids, style, speed)
        return audio.unsqueeze(0)

w = Wrap(model).eval()
ids = torch.randint(0, 100, (1, 16), dtype=torch.long)
style = torch.randn(1, 256)
speed = torch.tensor(1.0)

onnx_path = os.path.join(OUT, "kemetone.onnx")
t0 = time.time()
torch.onnx.export(
    w, (ids, style, speed), onnx_path,
    input_names=["ids", "style", "speed"], output_names=["audio"],
    dynamic_axes={"ids": {1: "n"}, "audio": {1: "t"}},
    opset_version=17, do_constant_folding=False, dynamo=False,
)
print("exported", round(os.path.getsize(onnx_path) / 1048576, 1), "MB in", round(time.time() - t0), "s")
import onnx as _onnx
_g = _onnx.load(onnx_path)
_ins = [i.name for i in _g.graph.input]
print("graph inputs:", _ins)
if "ids" not in _ins:
    raise SystemExit("BAD_EXPORT: the graph has no ids input, the text path was dropped")

# ---- 1) fold weight_norm (Mul of two initializers) into real Conv weights ----
# ORT's own graph optimizer constant-folds the whole graph, which turns
# parametrizations.weight_g * weight_v into a plain initializer the quantizer accepts.
import onnx
import onnxruntime as ort

folded = os.path.join(OUT, "kemetone.folded.onnx")
try:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = folded
    ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    print("folded", round(os.path.getsize(folded) / 1048576, 1), "MB")
except Exception as e:
    print("fold failed: %r" % (str(e)[:160],))
    folded = onnx_path

def input_feed(sess):
    feed = {}
    for i, inp in enumerate(sess.get_inputs()):
        name = inp.name
        low = name.lower()
        if "id" in low or "token" in low:
            feed[name] = ids.numpy()
        elif "style" in low or "ref" in low or "voice" in low:
            feed[name] = style.numpy()
        elif "speed" in low or "rate" in low:
            feed[name] = speed.numpy()
        else:
            raise RuntimeError("unknown input %s" % name)
    return feed

# ---- 2) static QDQ int8 with a tiny calibration set (dynamic Conv quant is not
# runnable on the CPU EP: it emits ConvInteger, which ORT CPU does not implement).
import numpy as np
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

class Calib(CalibrationDataReader):
    def __init__(self, n=6):
        rng = np.random.default_rng(0)
        self.items = []
        for i in range(n):
            ln = int(rng.integers(8, 40))
            self.items.append({
                "ids": rng.integers(1, 170, size=(1, ln)).astype(np.int64),
                "style": rng.standard_normal((1, 256)).astype(np.float32),
                "speed": np.array(1.0, dtype=np.float32),
            })
        self.i = 0
    def get_next(self):
        if self.i >= len(self.items):
            return None
        v = self.items[self.i]
        self.i += 1
        return v

q_path = os.path.join(OUT, "kemetone.int8.onnx")
try:
    quantize_static(folded, q_path, Calib(),
                    quant_format=QuantFormat.QDQ, per_channel=False,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    print("quantized[qdq-static]", round(os.path.getsize(q_path) / 1048576, 1), "MB")
except Exception as e:
    print("quantize[qdq-static] failed: %r" % (str(e)[:200],))
    q_path = None
    if os.path.exists(os.path.join(OUT, "kemetone.int8.onnx")):
        os.remove(os.path.join(OUT, "kemetone.int8.onnx"))

# fp16 as a fallback size win only if it still speaks; verified by the caller
fp16_path = os.path.join(OUT, "kemetone.fp16.onnx")
try:
    import onnx
    from onnxconverter_common import float16
    m16 = float16.convert_float_to_float16(onnx.load(onnx_path), keep_io_types=True)
    onnx.save(m16, fp16_path)
    print("fp16", round(os.path.getsize(fp16_path) / 1048576, 1), "MB (needs a listening check)")
except Exception as e:
    print("fp16 failed: %r" % (str(e)[:160],))
    fp16_path = None

# ---- 3) verify with the model's real input names ----
def check(path, label):
    try:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        feed = input_feed(sess)
        a = sess.run(None, feed)[0]
        with torch.no_grad():
            ref = w(ids, style, speed).numpy()
        n = min(ref.shape[-1], a.shape[-1])
        r = float(np.corrcoef(ref[0, 0, :n], a[0, 0, :n])[0, 1])
        print("%s inputs=%s out=%s finite=%s correlation=%.3f" % (
            label, [i.name for i in sess.get_inputs()], a.shape, bool(np.isfinite(a).all()), r))
    except Exception as e:
        print("%s CHECK_FAILED %r" % (label, str(e)[:200]))

check(onnx_path, "fp32")
if q_path:
    check(q_path, "int8")
print("DONE files:", sorted(os.listdir(OUT)))
