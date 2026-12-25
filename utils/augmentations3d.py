"""
utils/augmentations3d.py
------------------------
Light-weight 3D augmentations on numpy arrays (no extra dependencies).

    image : float32 [C, D, H, W]       mask : int64 [D, H, W]

Applied jointly (spatial) or to the image only (intensity):
    random flips along D / H / W, random 90-degree rotations in the H-W plane,
    random intensity scale + shift, additive Gaussian noise.
"""
import random
import numpy as np


class Compose3D:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomFlip3D:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask):
        for ax in range(3):                              # D, H, W
            if random.random() < self.p:
                image = np.flip(image, axis=ax + 1)
                mask  = np.flip(mask,  axis=ax)
        return image, mask


class RandomRot90InPlane:
    """Rotate by k*90 deg in the H-W plane (keeps voxel spacing consistent for anisotropic volumes)."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p and image.shape[2] == image.shape[3]:
            k = random.randint(1, 3)
            image = np.rot90(image, k, axes=(2, 3))
            mask  = np.rot90(mask,  k, axes=(1, 2))
        return image, mask


class RandomIntensity:
    def __init__(self, scale=(0.9, 1.1), shift=(-0.1, 0.1), p=0.5):
        self.scale, self.shift, self.p = scale, shift, p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image = image * random.uniform(*self.scale) + random.uniform(*self.shift)
        return image, mask


class RandomNoise:
    def __init__(self, std=0.05, p=0.2):
        self.std, self.p = std, p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image = image + np.random.normal(0.0, self.std, image.shape).astype(np.float32)
        return image, mask


def get_train_augmentations_3d():
    return Compose3D([RandomFlip3D(0.5), RandomRot90InPlane(0.5), RandomIntensity(p=0.5), RandomNoise(p=0.2)])
