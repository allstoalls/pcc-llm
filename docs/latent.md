# Local edits on Metal

Use `Region` to replace a rectangle in an existing latent buffer during
a generation step. This API operates on contiguous little-endian binary32
data in frame, row, column, channel order. Coordinates refer to latent
cells. A still image has one frame. The caller supplies both tensors and
chooses the model step. There is no video generator or model download.

For example, change a 5 by 7 rectangle at the same location in three
frames, starting at frame 2, row 9 and column 10.

```python
from pcc import gpu
from pcc_llm.latent import Region, patch_tensor

region = Region((8, 32, 48, 4), (2, 9, 10), (3, 5, 7))
patch = gpu.tensor(gpu.f32, replacement)
try:
    patch_tensor(latents, patch, region)
finally:
    patch.release()
```

Use a distinct owned tensor for the patch and a writable destination.
The model retains ownership of its latent tensor. The call is synchronous.
The patch holds exactly 420 values and the destination holds 49,152.
Unchanged cells stay on the device. Use `patch_bytes` on host copies as
an independent reference. A successful edit changes only this tensor.
It cannot guarantee what a decoder will draw in neighboring pixels.

## Choosing a launch

For the same shape, run the following with the PCC Metal backend using
the original latent bytes and replacement bytes.

```python
from pcc_llm.latent_tune import tune_patch

(group, items), samples = tune_patch(data, replacement, region)
patch_tensor(latents, patch, region, group, items)
```

The search rotates through five entries, including two 32-thread controls.
It compares 64 threads with one element each, 128 with two, and 256 with
four. Each launch writes disjoint cells. Every sample starts with a fresh
destination and must match the reference exactly. The timer covers a
batch of synchronous launches with resident tensors. Setup, validation
and readback are outside the timer. Discard the first rotation. A candidate
must beat the largest paired control deviation and win at least four of
five pairs. The returned setting applies to this input on this device.
Keep the raw samples and recheck a different region before changing a
default. The search does not update the engine or save a global policy.

From the [validation environment](validation.md), check device execution
and attention steering together.

```sh
python -m pytest -x -m metal tests/gpu_hardware/test_latent.py tests/gpu_hardware/test_attention_bias.py
```
