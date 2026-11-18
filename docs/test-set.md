# Check the predicted labels against the test set

The last loop counts the predicted classes for the first 100 images. The ten counters should sum to 100 even when every prediction is wrong.

After loading the model, compare the predictions with the original integer labels. The preprocessing cell already scaled `X_test` to the range 0–1. Running the division again would shrink every pixel by another factor of 255.

```python
scores = model.predict(X_test, verbose=0)
predicted = scores.argmax(axis=1)
actual = y_test.ravel()
assert scores.shape == (len(actual), 10)
print(f"Test accuracy: {(predicted == actual).mean():.2%}")

for i in np.flatnonzero(predicted != actual)[:5]:
    print(i, cifar_classes[actual[i]], "predicted as", cifar_classes[predicted[i]])
```

Use lowercase `y_test` for the integer labels. If only the one-hot matrix `Y_test` is available, recover the same labels with `Y_test.argmax(axis=1)`.
