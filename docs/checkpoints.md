# Keep the best validation checkpoint

The training cell saves a model to `./model/cifar10_epo_cnn.h5` whenever validation accuracy improves. A later cell calls `model.save` on the same path unconditionally. That second write can replace the best epoch with the last one.

Before starting a run, create the output directory in the kernel's working directory.

```python
from pathlib import Path

Path("model").mkdir(exist_ok=True)
print(Path("model").resolve())
```

Keep the existing checkpoint callback. Replace the two final save calls with separate filenames for the last epoch.

```python
model.save("./model/last.keras")
model.save_weights("./model/last.weights.h5")
```

The original `load_model('./model/cifar10_epo_cnn.h5')` call now reads the best checkpoint. To compare epochs, run `np.argmax(history.history['val_accuracy']) + 1` and compare it with `len(history.history['val_accuracy'])`. A fresh output directory per run keeps the next training session from replacing these files.
