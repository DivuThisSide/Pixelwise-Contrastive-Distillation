"""Read a torch .pth (zip) without torch and compare against the d2 .pkl (numpy) to confirm the 0.25 conv rescale."""
import pickle, zipfile, numpy as np, sys
class S:  # storage stub
    def __init__(self, dt): self.dt = dt
def load_pth(path):
    z = zipfile.ZipFile(path); names = z.namelist(); root = names[0].split("/")[0]
    dts = {"FloatStorage": np.float32, "LongStorage": np.int64, "DoubleStorage": np.float64, "HalfStorage": np.float16}
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name in dts: return dts[name]
            if name == "_rebuild_tensor_v2":
                def rb(storage, off, size, stride, *a):
                    return ("T", storage, off, tuple(size), tuple(stride))
                return rb
            if name == "OrderedDict":
                import collections; return collections.OrderedDict
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            _, st, key, loc, n = pid
            return (st, key)
    sd = U(z.open(f"{root}/data.pkl")).load()
    out = {}
    for k, (t, (dt, key), off, size, stride) in sd.items():
        arr = np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dt)
        n = int(np.prod(size)) if size else 1
        out[k] = arr[off:off + n].reshape(size) if size else arr[off:off+1].reshape(())
    return out
if __name__ == "__main__":
    pth, pkl = sys.argv[1:3]
    t = load_pth(pth); d = pickle.load(open(pkl, "rb"))["model"]
    print(len(t), "tensors in pth;", len(d), "in pkl")
    for kt, kd in [("conv1.weight", "stem.conv1.weight"), ("layer1.0.conv1.weight", "res2.0.conv1.weight"),
                   ("layer4.1.conv2.weight", "res5.1.conv2.weight"), ("bn1.running_var", "stem.conv1.norm.running_var")]:
        a, b = t[kt].astype(np.float64), d[kd].astype(np.float64)
        print("%-26s ratio pkl/pth = %.4f" % (kt, np.abs(b).mean() / np.abs(a).mean()))
