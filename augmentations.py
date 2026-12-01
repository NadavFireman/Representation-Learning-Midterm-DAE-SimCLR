import torch
from torchvision.transforms import v2

# Per-channel mean and std of the Tiny-ImageNet train split (90,000 images), pixels in [0, 1]
TINY_IMAGENET_MEAN = (0.4804, 0.4482, 0.3976)
TINY_IMAGENET_STD = (0.2764, 0.2688, 0.2816)

# --augment: what the training images of a classifier get
AUGMENTS = {
    "none": [],
    "flip": [v2.RandomHorizontalFlip(p=0.5)],
    "crop": [v2.RandomHorizontalFlip(p=0.5), v2.RandomCrop(64, padding=4)],  # a shift of up to 4 pixels
    "crop_rotate": [v2.RandomHorizontalFlip(p=0.5), v2.RandomCrop(64, padding=4), v2.RandomRotation(10)],
    "crop_jitter": [v2.RandomHorizontalFlip(p=0.5), v2.RandomCrop(64, padding=4),
                    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)],
    "flip_rotate": [v2.RandomHorizontalFlip(p=0.5), v2.RandomRotation(10)],
    "flip_jitter": [v2.RandomHorizontalFlip(p=0.5), v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)],
    "flip_rotate_jitter": [v2.RandomHorizontalFlip(p=0.5), v2.RandomRotation(10),
                           v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)],
}


def build_transforms(image_size=64, augment="flip"):
    """Train and eval transforms: image_size x image_size, normalized with the Tiny-ImageNet
    values. Train adds AUGMENTS[augment]. The DAE noise is added in the model, not here."""
    resize = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),  # uint8 [0, 255] -> float [0, 1]
        v2.Resize(image_size, antialias=True),  # shorter side -> 64, proportions kept
        v2.CenterCrop(image_size),  # longer side cut to 64 -> [3, 64, 64]
    ]
    normalize = v2.Normalize(TINY_IMAGENET_MEAN, TINY_IMAGENET_STD)
    train_transform = v2.Compose(resize + AUGMENTS[augment] + [normalize])
    eval_transform = v2.Compose(resize + [normalize])
    return train_transform, eval_transform


class ContrastiveTransformations:
    """Apply one transform twice and return the two views.

    Each call samples new random parameters, so xi and xj differ.
    The base transform is whatever policy you pass in.
    """

    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        xi = self.base_transforms(x)
        xj = self.base_transforms(x)
        return xi, xj


# --recipe: the B2 pool. A recipe joins names with "+", applied in this order
SIMCLR_POOL = {
    "crop": [v2.RandomResizedCrop(64, antialias=True), v2.RandomHorizontalFlip(p=0.5)],
    "color": [v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8), v2.RandomGrayscale(p=0.2)],
    "blur": [v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.5)],  # ~10% of 64, odd
    "cutout": [v2.RandomErasing(p=0.5, scale=(0.02, 0.25), value=0)],
}
SIMCLR_DEFAULT = "crop+color+blur"  # the SimCLR recipe from lec4


def build_simclr_transform(recipe=SIMCLR_DEFAULT, image_size=64):
    """One SimCLR view: same resize as build_transforms, the recipe's augmentations, then normalize."""
    names = recipe.split("+")
    unknown = set(names) - set(SIMCLR_POOL)
    if unknown:
        raise ValueError(f"unknown augmentations: {unknown}")
    augs = [aug for name in SIMCLR_POOL if name in names for aug in SIMCLR_POOL[name]]
    resize = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
              v2.Resize(image_size, antialias=True), v2.CenterCrop(image_size)]
    return v2.Compose(resize + augs + [v2.Normalize(TINY_IMAGENET_MEAN, TINY_IMAGENET_STD)])
