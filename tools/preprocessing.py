import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torchvision.ops import roi_align
from torchvision.transforms.v2 import functional as F


def extract_image_patch(image, bbox, patch_shape=None):
    """Extract an image patch (defined by a bounding box) from an image
    Parameters
    ----------
    image : torch.tensor | ndarray
        The full image (3 dimensions, with an RGB or grayscale channel).
    bbox : array_like
        The bounding box in format (tx, ty, width, height).
    patch_shape : Optional[array_like]
        This parameter can be used to enforce a desired patch shape
        (height, width). First, the `bbox` is adapted to the aspect ratio
        of the patch shape, then it is clipped at the image boundaries.
        If None, the shape is computed from :arg:`bbox`.
    Returns
    -------
    ndarray | NoneType
        An image patch showing the :arg:`bbox`, optionally reshaped to
        :arg:`patch_shape`.
        Returns None if the bounding box is empty or fully outside of the image
        boundaries.
    """

    if len(image.shape) != 3:
        raise NotImplementedError(
            "Only image arrays of 3 dimensions are supported.")

    if image.shape[0] <= 3:
        ch, h, w = image.shape
    elif image.shape[2] <= 3:
        h, w, ch = image.shape
    else:
        raise ValueError(
            "Input image does not contain an RGB or gray channel.")

    bbox = np.array(bbox)
    if patch_shape is not None:
        # correct aspect ratio to patch shape
        target_aspect = float(patch_shape[1]) / patch_shape[0]
        new_width = target_aspect * bbox[3]
        bbox[0] -= (new_width - bbox[2]) / 2
        bbox[2] = new_width

    # convert to top left, bottom right
    bbox[2:] += bbox[:2]
    bbox = bbox.astype(int)

    # clip at image boundaries
    bbox[:2] = np.maximum(0, bbox[:2])
    bbox[2:] = np.minimum([w, h], bbox[2:])

    if np.any(bbox[:2] >= bbox[2:]):
        return None
    sx, sy, ex, ey = bbox

    if image.shape[0] <= 3:
        image = image[:, sy:ey, sx:ex]
    else:
        image = image[sy:ey, sx:ex, :]
    return image


def create_extractor(device, extractor_class, image_shape=(224, 224), **kwargs):
    image_encoder = extractor_class(**kwargs)
    normalize = T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )

    def encoder(image, boxes):
        if len(boxes) == 0:
            return torch.tensor([], device=device)

        image = normalize(image).unsqueeze(0)
        boxes = torch.tensor([[0] + box for box in boxes], device=device)
        crops = roi_align(image, boxes, image_shape, aligned=True)

        return image_encoder(crops)

    return encoder


def fliplr(img):
    """ flip a batch of images horizontally """
    # N x C x H x W
    return F.horizontal_flip(img)
