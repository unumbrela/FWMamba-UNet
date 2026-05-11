# FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet for Medical Image Segmentation

> **[ICIC 2026 Oral]** Official PyTorch implementation of *"FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet for Medical Image Segmentation"*

---

## 📢 News

- **[2026-05]** Our paper was accepted as **Oral presentation** at ICIC 2026!
- Code will be released upon paper publication. Stay tuned!

---

## Abstract

Mamba-based architectures have shown great promise in medical image segmentation, yet their inherent low-frequency bias in State Space Models (SSMs) leads to blurry boundary predictions. We propose **FWMamba-UNet**, a frequency-wavelet enhanced Mamba UNet that explicitly compensates this limitation from the frequency domain perspective. Our method introduces three core contributions:

1. **FW-Mamba Block**: Discrete Wavelet Transform (DWT) decomposition inside each Mamba block with learnable frequency band weights, enabling the model to attend to both low- and high-frequency features.
2. **EAFF-Skip**: Edge-Aware Frequency Fusion skip connection that preserves fine boundary details across encoder-decoder pathways.
3. **Frequency-Aware Composite Loss**: A multi-term loss combining Dice, Cross-Entropy, edge loss, and frequency domain consistency loss to supervise both spatial and spectral accuracy.

Extensive experiments on Synapse (multi-organ CT), ACDC (cardiac MRI), and ISIC 2018 (skin lesion) demonstrate state-of-the-art performance over existing Mamba-based segmentation methods.

---

## Architecture

![FWMamba-UNet Architecture](assets/architecture.png)

*(Figure will be updated upon release)*

---

## Code Release

**The code will be made publicly available upon paper publication at ICIC 2026.**

If you find this work interesting, please ⭐ **star this repository** to be notified when the code drops.

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{fwmamba_unet_2026,
  title     = {FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet for Medical Image Segmentation},
  booktitle = {Proceedings of the 22nd International Conference on Intelligent Computing (ICIC 2026)},
  publisher = {Springer},
  series    = {Lecture Notes in Computer Science},
  year      = {2026}
}
```

*(Full citation details will be updated upon publication)*

---

## Acknowledgements

This work builds upon [VM-UNet](https://github.com/JCruan519/VM-UNet). We thank the authors for their excellent open-source work.

---

## License

This project will be released under the MIT License.
