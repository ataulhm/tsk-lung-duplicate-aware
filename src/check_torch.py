"""Quick check that the PyTorch backend sees the GPU and runs: python check_torch.py"""
import time, numpy as np, torch
import nf_torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| device used:", nf_torch.DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
rng = np.random.default_rng(0); X = rng.normal(size=(800, 23)).astype(np.float32); y = (X[:, 0] > 0).astype(int)
t = time.time(); m = nf_torch.fit_keras(nf_torch.TSK(8, 23, 2), X, y, seed=42, groups=np.arange(800))
print("TSK-R8 test fit: %.1f s, best epoch %d, train acc %.3f" % (time.time() - t, m.best_epoch, (m.predict(X).argmax(1) == y).mean()))
