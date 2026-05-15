"""
FWVMUNet: Frequency-Wavelet Enhanced VM-UNet model wrapper.
"""
import torch
from torch import nn
from .fwvmamba import FWVSSM


class FWVMUNet(nn.Module):
    def __init__(
        self,
        input_channels=3,
        num_classes=1,
        depths=[2, 2, 9, 2],
        depths_decoder=[2, 9, 2, 2],
        drop_path_rate=0.2,
        load_ckpt_path=None,
    ):
        super().__init__()
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes

        self.fwvmunet = FWVSSM(
            in_chans=input_channels,
            num_classes=num_classes,
            depths=depths,
            depths_decoder=depths_decoder,
            drop_path_rate=drop_path_rate,
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        logits = self.fwvmunet(x)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        else:
            return logits

    def load_from(self):
        """Load pretrained VMamba weights (encoder + mirror to decoder).

        Only loads weights that match in shape - new FW modules
        (freq_branch, eaff_skips, beta) will be randomly initialized.
        """
        if self.load_ckpt_path is None:
            return

        model_dict = self.fwvmunet.state_dict()
        checkpoint = torch.load(self.load_ckpt_path, weights_only=False)
        pretrained_dict = checkpoint['model']

        # Load matching encoder weights
        new_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        model_dict.update(new_dict)
        print(f'Encoder: Total model_dict: {len(model_dict)}, '
              f'Total pretrained_dict: {len(pretrained_dict)}, '
              f'update: {len(new_dict)}')
        self.fwvmunet.load_state_dict(model_dict)

        not_loaded = [k for k in pretrained_dict if k not in new_dict]
        print(f'Not loaded keys: {not_loaded[:10]}...' if len(not_loaded) > 10
              else f'Not loaded keys: {not_loaded}')
        print("encoder loaded finished!")

        # Mirror encoder weights to decoder
        pretrained_dict2 = {}
        for k, v in pretrained_dict.items():
            if 'layers.0' in k:
                pretrained_dict2[k.replace('layers.0', 'layers_up.3')] = v
            elif 'layers.1' in k:
                pretrained_dict2[k.replace('layers.1', 'layers_up.2')] = v
            elif 'layers.2' in k:
                pretrained_dict2[k.replace('layers.2', 'layers_up.1')] = v
            elif 'layers.3' in k:
                pretrained_dict2[k.replace('layers.3', 'layers_up.0')] = v

        new_dict2 = {
            k: v for k, v in pretrained_dict2.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        model_dict.update(new_dict2)
        print(f'Decoder: Total pretrained_dict: {len(pretrained_dict2)}, '
              f'update: {len(new_dict2)}')
        self.fwvmunet.load_state_dict(model_dict)

        not_loaded2 = [k for k in pretrained_dict2 if k not in new_dict2]
        print(f'Not loaded keys: {not_loaded2[:10]}...' if len(not_loaded2) > 10
              else f'Not loaded keys: {not_loaded2}')
        print("decoder loaded finished!")
