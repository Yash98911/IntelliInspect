import torch
from anomalib.models import Patchcore

def load_patchcore():
    model = Patchcore(
        backbone="resnet18",
        layers=["layer2"],
        pre_trained=False,
        coreset_sampling_ratio=0.001,
        pre_processor=Patchcore.configure_pre_processor(
            image_size=(64, 400)
        )
    )

    checkpoint = torch.load(
        "models/patchcore/patchcore_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model