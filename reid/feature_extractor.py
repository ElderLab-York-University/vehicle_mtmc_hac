import numpy as np
import torch
from tools.preprocessing import fliplr


class FeatureExtractor:
    def __init__(self, model):
        self.model = model
        model.eval()
        self.device = next(iter(model.parameters())).device
        self.dtype = next(iter(model.parameters())).dtype

    def __call__(self, X):
        X_flip = fliplr(X)

        with torch.inference_mode():
            Y = self.model(X)
            Y_flip = self.model(X_flip)

            Y += Y_flip
            Y_norm = torch.norm(Y, p=2, dim=1, keepdim=True)
            Y = Y.div(Y_norm.expand_as(Y))

        return Y
