"""TensorFlow/Keras backend for the neuro-fuzzy models (TSK and ANFIS-grid4).
Earlier implementation, kept for reference; the paper results come from the PyTorch backend (nf_torch.py). Select this one with NF_BACKEND=tf.
"""
import itertools, os
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit


class TSK(tf.keras.layers.Layer):
    """First-order TSK: Gaussian MFs, normalised firing (softmax of -distance), linear consequents."""
    def __init__(self, R, D, C, **kw):
        super().__init__(**kw); self.R, self.D, self.C = R, D, C
    def build(self, s):
        self.c = self.add_weight(shape=(self.R, self.D), initializer="random_normal", name="centers")
        self.s = self.add_weight(shape=(self.R, self.D), initializer=tf.keras.initializers.Constant(1.0), name="sigmas")
        self.W = self.add_weight(shape=(self.R, self.D, self.C), initializer="random_normal", name="W")
        self.b = self.add_weight(shape=(self.R, self.C), initializer="zeros", name="b")
    def firing(self, x):
        sig = tf.nn.softplus(self.s) + 1e-6
        dist = tf.reduce_sum(tf.square(tf.expand_dims(x, 1) - self.c) / (2 * tf.square(sig)), -1)
        return tf.nn.softmax(-dist, -1)
    def call(self, x):
        w = self.firing(x)
        lin = tf.einsum("bd,rdc->brc", x, self.W) + self.b
        return tf.reduce_sum(tf.expand_dims(w, -1) * lin, 1)


class ANFISGrid(tf.keras.layers.Layer):
    """Classic ANFIS-style grid partition: 2 shared Gaussian MFs per input, all 2^D rules (D small)."""
    def __init__(self, D, C, **kw):
        super().__init__(**kw); self.D, self.C = D, C
        self.idx = np.array(list(itertools.product([0, 1], repeat=D)), dtype=np.int32)  # (R, D)
        self.R = len(self.idx)
    def build(self, s):
        self.m = self.add_weight(shape=(self.D, 2), initializer=tf.keras.initializers.Constant([[-1.0, 1.0]] * self.D), name="mf_c")
        self.s = self.add_weight(shape=(self.D, 2), initializer=tf.keras.initializers.Constant(1.0), name="mf_s")
        self.W = self.add_weight(shape=(self.R, self.D, self.C), initializer="random_normal", name="W")
        self.b = self.add_weight(shape=(self.R, self.C), initializer="zeros", name="b")
    def call(self, x):
        sig = tf.nn.softplus(self.s) + 1e-6
        cr = tf.stack([tf.gather(self.m[d], self.idx[:, d]) for d in range(self.D)], 1)   # (R, D)
        sr = tf.stack([tf.gather(sig[d], self.idx[:, d]) for d in range(self.D)], 1)
        dist = tf.reduce_sum(tf.square(tf.expand_dims(x, 1) - cr) / (2 * tf.square(sr)), -1)
        w = tf.nn.softmax(-dist, -1)
        lin = tf.einsum("bd,rdc->brc", x, self.W) + self.b
        return tf.reduce_sum(tf.expand_dims(w, -1) * lin, 1)


def fit_keras(layer, Xtr, ytr, seed, epochs=150, groups=None, early_stopping=True):
    """Adam, early stopping on 15% of the training data.
    groups=None : last 15% of rows (used only on unique records, where rows cannot repeat).
    groups given: a GroupShuffleSplit, so records of one group are all in the fit part or all in the
                  validation part (pass np.arange(n) for a plain random split).
    early_stopping=False : no validation part, all rows for `epochs` epochs.
    The returned model carries .best_epoch (epoch with the lowest validation loss, or `epochs`)."""
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((Xtr.shape[1],))
    m = tf.keras.Model(inp, layer(inp))
    m.compile(tf.keras.optimizers.Adam(1e-2), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    if not early_stopping:
        m.fit(Xtr, ytr, epochs=epochs, batch_size=32, verbose=0)
        m.best_epoch = epochs
        return m
    cb = [tf.keras.callbacks.EarlyStopping("val_loss", patience=15, restore_best_weights=True)]
    if groups is None:
        h = m.fit(Xtr, ytr, validation_split=0.15, epochs=epochs, batch_size=32, verbose=0, callbacks=cb)
    else:
        fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, groups))
        h = m.fit(Xtr[fit_i], ytr[fit_i], validation_data=(Xtr[val_i], ytr[val_i]), epochs=epochs, batch_size=32,
                  verbose=0, callbacks=cb)
    m.best_epoch = int(np.argmin(h.history["val_loss"])) + 1
    return m
