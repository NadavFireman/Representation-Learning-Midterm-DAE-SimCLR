import torch
from torch import nn, optim
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import torchvision
from torchvision.models.resnet import BasicBlock

from augmentations import TINY_IMAGENET_MEAN, TINY_IMAGENET_STD
from losses import alignment, dcl_loss, nt_xent_loss, triplet_loss, uniformity

BACKBONES = ("small", "resnet18")  # --backbone: the encoder of every model
DECODERS = ("light", "resnet18")  # --decoder: the decoder of the DAE
# --activation of the encoder; None: the backbone's own (CNN-3: GELU, ResNet-18: ReLU)
ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU, "silu": nn.SiLU, "mish": nn.Mish}
# --optimizer of the classifiers. SGD with Nesterov momentum; the others are Adam variants.
OPTIMIZERS = {"adamw": optim.AdamW, "adam": optim.Adam, "nadam": optim.NAdam, "radam": optim.RAdam,
              "sgd": lambda groups, **kw: optim.SGD(groups, momentum=0.9, nesterov=True, **kw)}
# --noise_type of the DAE; patch_mask (MAE) and block (context encoder) hide regions, not pixels
NOISE_TYPES = ("gaussian", "mask", "salt_pepper", "patch_mask", "block")
SCHEDULERS = ("none", "cosine")  # --scheduler of the DAE
CONTRASTIVE_LOSSES = ("nt_xent", "triplet", "dcl")  # --contrastive_loss of SimCLR


def build_encoder(latent_dim, backbone="small", activation=None, channels=(32, 64)):
    """The encoder f_theta: [B, 3, 64, 64] -> h [B, latent_dim].

    "small": the encoder of the lec4 SimCLR class, with GELU (chosen by the search);
    channels: of its two conv layers. "resnet18": build_resnet18_encoder.
    """
    if backbone == "resnet18":
        encoder = build_resnet18_encoder(latent_dim)
        if activation is not None:
            swap_activation(encoder, ACTIVATIONS[activation])
        return encoder
    act = ACTIVATIONS[activation or "gelu"]
    c1, c2 = channels
    return nn.Sequential(
        nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, c1, 32, 32]
        act(),  # [B, c1, 32, 32] -> [B, c1, 32, 32]
        nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),  # [B, c1, 32, 32] -> [B, c2, 16, 16]
        act(),  # [B, c2, 16, 16] -> [B, c2, 16, 16]
        nn.Flatten(),  # [B, c2, 16, 16] -> [B, c2 * 256]
        nn.Linear(c2 * 16 * 16, latent_dim),  # [B, c2 * 256] -> [B, latent_dim]
    )


def swap_activation(module, act):
    """Replace every nn.ReLU inside module (torchvision's ResNet) with act()."""
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, act())
        else:
            swap_activation(child, act)


def build_resnet18_encoder(latent_dim):
    """ResNet-18 as the encoder: [B, 3, 64, 64] -> h [B, latent_dim].

    torchvision's model, random weights. For 64x64 images: conv1 is 3x3 stride 1 and no
    maxpool, so the last feature map is 8x8 and not 2x2; fc gives h.
    """
    encoder = torchvision.models.resnet18(weights=None, num_classes=latent_dim)  # fc: [B, 512] -> [B, latent_dim]
    encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)  # [B, 3, 64, 64] -> [B, 64, 64, 64]
    encoder.maxpool = nn.Identity()  # [B, 64, 64, 64] -> [B, 64, 64, 64]
    # layer1: [B, 64, 64, 64], layer2: [B, 128, 32, 32], layer3: [B, 256, 16, 16],
    # layer4: [B, 512, 8, 8], avgpool + flatten: [B, 512], fc: [B, latent_dim]
    return encoder


def build_decoder(latent_dim, decoder="light", channels=(32, 64), activation=None):
    """The decoder g_phi: h [B, latent_dim] -> [B, 3, 64, 64].

    "light": the mirror of the small encoder, as in the course AutoEncoder. No activation on
    the last layer: the target is normalized. "resnet18": build_resnet18_decoder.
    """
    if decoder == "resnet18":
        return build_resnet18_decoder(latent_dim)
    act = ACTIVATIONS[activation or "gelu"]
    c1, c2 = channels
    return nn.Sequential(
        nn.Linear(latent_dim, c2 * 16 * 16),  # [B, latent_dim] -> [B, c2 * 256]
        act(),  # [B, c2 * 256] -> [B, c2 * 256]
        nn.Unflatten(1, (c2, 16, 16)),  # [B, c2 * 256] -> [B, c2, 16, 16]
        nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, c2, 16, 16] -> [B, c1, 32, 32]
        act(),  # [B, c1, 32, 32] -> [B, c1, 32, 32]
        nn.ConvTranspose2d(c1, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, c1, 32, 32] -> [B, 3, 64, 64]
    )


def resnet18_up_stage(in_channels, out_channels, upsample):
    """One stage of the inverted ResNet-18: two torchvision BasicBlocks, then double H and W.
    When the channels change, the shortcut is a 1x1 convolution, as in ResNet."""
    shortcut = None
    if in_channels != out_channels:
        shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),  # [B, in, H, W] -> [B, out, H, W]
            nn.BatchNorm2d(out_channels),
        )
    layers = [
        BasicBlock(in_channels, out_channels, downsample=shortcut),  # [B, in, H, W] -> [B, out, H, W]
        BasicBlock(out_channels, out_channels),  # [B, out, H, W] -> [B, out, H, W]
    ]
    if upsample:
        layers.append(nn.Upsample(scale_factor=2, mode="nearest"))  # [B, out, H, W] -> [B, out, 2H, 2W]
    return nn.Sequential(*layers)


def build_resnet18_decoder(latent_dim):
    """The inverted ResNet-18 (lecture 3): h [B, latent_dim] -> [B, 3, 64, 64].

    Each stage mirrors one stage of build_resnet18_encoder, in reverse order.
    No skip connections from the encoder: everything passes through h.
    """
    return nn.Sequential(
        nn.Linear(latent_dim, 512 * 8 * 8),  # [B, latent_dim] -> [B, 32768]
        nn.ReLU(),  # [B, 32768] -> [B, 32768]
        nn.Unflatten(1, (512, 8, 8)),  # [B, 32768] -> [B, 512, 8, 8]
        resnet18_up_stage(512, 256, upsample=True),  # [B, 512, 8, 8] -> [B, 256, 16, 16]
        resnet18_up_stage(256, 128, upsample=True),  # [B, 256, 16, 16] -> [B, 128, 32, 32]
        resnet18_up_stage(128, 64, upsample=True),  # [B, 128, 32, 32] -> [B, 64, 64, 64]
        resnet18_up_stage(64, 64, upsample=False),  # [B, 64, 64, 64] -> [B, 64, 64, 64]
        nn.Conv2d(64, 3, kernel_size=3, padding=1),  # [B, 64, 64, 64] -> [B, 3, 64, 64], no activation
    )


class DenoisingAutoEncoder(pl.LightningModule):
    """Denoising autoencoder: corrupted image in, clean image out.

    The course AutoEncoder (lec5) with a corrupted input; the loss compares the
    reconstruction with the clean image. noise_type:
        "gaussian":    x + noise_level * N(0, 1)
        "mask":        a noise_level fraction of the pixels is set to 0 (the mean color)
        "salt_pepper": a noise_level fraction of the pixels is set to black or white
        "patch_mask":  a noise_level fraction of the patches is set to 0 (MAE)
        "block":       one random square, noise_level of the image, is set to 0 (context encoder)
    noise_level=0 is the plain autoencoder (the AE baseline).
    In val and test the noise of batch i comes from seed i: the same corrupted images every epoch.
    dropout: share of h zeroed before the decoder, in training only.
    """

    def __init__(self, learning_rate, latent_dim, noise_type, noise_level, weight_decay=0.0,
                 backbone="small", decoder="light", activation=None, channels=(32, 64), dropout=0.0,
                 optimizer="adamw", scheduler="none", patch_size=8,
                 noise_type2="none", noise_level2=0.0, noise_level_end=None, loss="mse"):
        super().__init__()
        self.save_hyperparameters()  # the arguments -> self.hparams
        # Black (pixel 0) and white (pixel 1) after normalization, for salt_pepper
        mean = torch.tensor(TINY_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(TINY_IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("black", (0 - mean) / std)  # [1, 3, 1, 1]
        self.register_buffer("white", (1 - mean) / std)

        self.encoder = build_encoder(latent_dim, backbone, activation, channels)
        self.dropout = nn.Dropout(dropout)  # no weights: the encoder file stays the same
        self.decoder = build_decoder(latent_dim, decoder, channels, activation)
        self.loss_fn = nn.L1Loss() if loss == "l1" else nn.MSELoss()

    def forward(self, x):
        h = self.encoder(x)     # [B, 3, 64, 64] -> [B, latent_dim]
        return self.decoder(self.dropout(h))  # [B, latent_dim] -> [B, 3, 64, 64]

    def add_noise(self, x, generator=None):
        """Corrupt the normalized images x [B, 3, 64, 64]. generator=None: new noise every call (training)."""
        x = self._corrupt(x, self.hparams.noise_type, self.noise_level(), generator)
        if self.hparams.noise_type2 != "none":
            x = self._corrupt(x, self.hparams.noise_type2, self.hparams.noise_level2, generator)  # stacked
        return x

    def noise_level(self):
        """noise_level, or with noise_level_end the level of this epoch: a straight line from the first to the last."""
        end = self.hparams.noise_level_end
        if end is None or self._trainer is None:
            return self.hparams.noise_level
        progress = min(self.current_epoch / max(self.trainer.max_epochs - 1, 1), 1.0)
        return self.hparams.noise_level + (end - self.hparams.noise_level) * progress

    def _corrupt(self, x, noise_type, noise_level, generator):
        """One noise of NOISE_TYPES at noise_level."""
        if noise_type == "gaussian":
            noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
            return x + noise_level * noise
        if noise_type == "patch_mask":
            p = self.hparams.patch_size
            r = torch.rand((x.size(0), 1, x.size(2) // p, x.size(3) // p), generator=generator, device=x.device)  # [B, 1, 64/p, 64/p]
            keep = (r >= noise_level).repeat_interleave(p, 2).repeat_interleave(p, 3)  # one number per patch -> [B, 1, 64, 64]
            return x * keep  # the picked patches -> 0, the mean color
        if noise_type == "block":
            side = round(x.size(2) * noise_level ** 0.5)  # the square covers noise_level of the image
            top, left = torch.randint(0, x.size(2) - side + 1, (2, x.size(0), 1, 1, 1), generator=generator, device=x.device)
            rows = torch.arange(x.size(2), device=x.device).view(1, 1, -1, 1)
            cols = torch.arange(x.size(3), device=x.device).view(1, 1, 1, -1)
            hidden = (rows >= top) & (rows < top + side) & (cols >= left) & (cols < left + side)  # [B, 1, 64, 64]
            return x * ~hidden  # the square -> 0, the mean color
        # mask and salt_pepper: one random number per pixel, shared by the 3 channels
        r = torch.rand((x.size(0), 1, x.size(2), x.size(3)), generator=generator, device=x.device, dtype=x.dtype)  # [B, 1, 64, 64]
        if noise_type == "mask":
            return x * (r >= noise_level)  # the picked pixels -> 0, the mean color
        if noise_type == "salt_pepper":
            x = torch.where(r < noise_level / 2, self.black, x)  # pepper: -> black
            return torch.where(r > 1 - noise_level / 2, self.white, x)  # salt: -> white
        raise ValueError(f"unknown noise_type: {noise_type}")

    def _fixed_generator(self, batch_idx):
        """The same noise for batch batch_idx in every epoch and every trial."""
        return torch.Generator(device=self.device).manual_seed(batch_idx)

    def training_step(self, batch, batch_idx):
        loss, recon, x, x_noisy = self._common_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        if batch_idx == 0:
            self._log_reconstructions(x, x_noisy, recon, "train_reconstructions")
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        loss, recon, x, x_noisy = self._common_step(batch, self._fixed_generator(batch_idx))
        if dataloader_idx == 1:  # the test set, for the test curve only
            self.log("testcurve_loss", loss, on_step=False, on_epoch=True, add_dataloader_idx=False)
            return loss
        # add_dataloader_idx=False keeps the name "val_loss" with two loaders.
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, add_dataloader_idx=False)
        if batch_idx == 0 and not self.trainer.sanity_checking:
            self._log_reconstructions(x, x_noisy, recon, "val_reconstructions")
        return loss

    def test_step(self, batch, batch_idx):
        loss, recon, x, x_noisy = self._common_step(batch, self._fixed_generator(batch_idx))
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        if batch_idx == 0:
            self._log_reconstructions(x, x_noisy, recon, "test_reconstructions")
        return loss

    def _common_step(self, batch, generator=None):
        x, _ = batch  # x: [B, 3, 64, 64], clean; the label is unused
        x_noisy = self.add_noise(x, generator)
        recon = self(x_noisy)
        loss = self.loss_fn(recon, x)  # compared with the clean image, not the noisy one
        return loss, recon, x, x_noisy

    def _log_reconstructions(self, x, x_noisy, recon, tag):
        """Top row: clean inputs. Middle row: noisy inputs. Bottom row: reconstructions."""
        if self.logger is None:
            return
        n = min(8, x.size(0))
        images = torch.cat([x[:n], x_noisy[:n], recon[:n]]).detach().float().cpu()
        grid = torchvision.utils.make_grid(images, nrow=n, normalize=True)  # rescaled to [0, 1] for display
        self.logger.experiment.add_image(tag, grid, self.global_step)

    def configure_optimizers(self):
        optimizer = OPTIMIZERS[self.hparams.optimizer](self.parameters(), lr=self.hparams.learning_rate,
                                                       weight_decay=self.hparams.weight_decay)
        if self.hparams.scheduler == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)  # one step per epoch
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        return optimizer


class EncoderClassifier(pl.LightningModule):
    """Encoder plus a new linear head: linear probe, fine-tuning and transfer.

    encoder_path: the state_dict saved after pretraining (None = random-init baseline).
    freeze_encoder=True trains only the head (linear probe); False trains everything.
    finetune_from (ResNet-18, e.g. "layer3"): the encoder layers before it stay frozen.
    dropout: the share of h zeroed before the head, in training only.
    head_lr_mult: the head's lr as a multiple of the encoder's.
    """

    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path=None, freeze_encoder=False,
                 backbone="small", label_smoothing=0.0, finetune_from=None, dropout=0.0, weight_decay=0.0,
                 head_lr_mult=1.0, optimizer="adamw", activation=None, channels=(32, 64)):
        super().__init__()
        self.save_hyperparameters()  # the arguments -> self.hparams

        self.encoder = build_encoder(latent_dim, backbone, activation, channels)
        if encoder_path is not None:
            # Weights from pretraining
            state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state_dict)

        self.dropout = nn.Dropout(dropout)  # no weights: old checkpoints still load
        self.head = nn.Linear(latent_dim, num_classes)  # [B, latent_dim] -> [B, num_classes]

        # A frozen encoder stays in eval mode (BatchNorm stats); see train() below.
        if freeze_encoder:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Partial fine-tuning: freeze the encoder layers that come before finetune_from.
        self.frozen_layers = []
        if finetune_from is not None:
            names = [name for name, _ in self.encoder.named_children()]
            if finetune_from not in names:
                raise ValueError(f"finetune_from={finetune_from!r} is not a layer of the encoder: {names}")
            self.frozen_layers = [getattr(self.encoder, name) for name in names[:names.index(finetune_from)]]
            for layer in self.frozen_layers:
                layer.eval()
                for p in layer.parameters():
                    p.requires_grad = False

        # label_smoothing: the target puts 1 - label_smoothing on the true class.
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # Top-1 and top-5 accuracy (the assignment), and macro precision, recall, F1 and AUROC
        metrics = torchmetrics.MetricCollection({
            # average="micro": correct images / all images
            "accuracy": torchmetrics.classification.MulticlassAccuracy(num_classes, average="micro"),
            "top5_accuracy": torchmetrics.classification.MulticlassAccuracy(num_classes, top_k=5, average="micro"),
            "precision": torchmetrics.classification.MulticlassPrecision(num_classes, average="macro"),
            "recall": torchmetrics.classification.MulticlassRecall(num_classes, average="macro"),
            "f1": torchmetrics.classification.MulticlassF1Score(num_classes, average="macro"),
            "auroc": torchmetrics.classification.MulticlassAUROC(num_classes, average="macro"),
            # ECE: how far the confidence is from the accuracy (overconfidence), over 15 bins
            "calibration_error": torchmetrics.classification.MulticlassCalibrationError(num_classes, n_bins=15),
        })
        self.val_metrics = metrics.clone(prefix="val_")  # val_accuracy drives EarlyStopping
        self.test_metrics = metrics.clone(prefix="test_")
        # The test set after every epoch, to plot only
        self.testcurve_metrics = metrics.clone(prefix="testcurve_")
        self.train_accuracy = torchmetrics.classification.MulticlassAccuracy(num_classes, average="micro")
        # Rows: the true class, columns: the predicted class
        self.test_confusion = torchmetrics.classification.MulticlassConfusionMatrix(num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.hparams.freeze_encoder:
            self.encoder.eval()
        for layer in self.frozen_layers:  # partial fine-tuning
            layer.eval()
        return self

    def forward(self, x):
        h = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
        return self.head(self.dropout(h))  # [B, latent_dim] -> [B, num_classes]

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        self.train_accuracy(scores, y)
        self.log_dict(
            {"train_loss": loss, "train_accuracy": self.train_accuracy},
            on_step=True, on_epoch=True, prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        loss, scores, y = self._common_step(batch, batch_idx)
        # dataloader_idx 1 is the test set (the test curve). float(): float16 is too coarse for AUROC
        split, metrics, prog_bar = ("testcurve", self.testcurve_metrics, False) if dataloader_idx == 1 else ("val", self.val_metrics, True)
        metrics.update(scores.float(), y)
        self.log(f"{split}_loss", loss, on_step=False, on_epoch=True, prog_bar=prog_bar, add_dataloader_idx=False)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=prog_bar, add_dataloader_idx=False)
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        self.test_metrics.update(scores.float(), y)
        self.test_confusion.update(scores, y)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log_dict(self.test_metrics, on_step=False, on_epoch=True)
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 3, 64, 64]
        outputs = self.forward(x)
        loss = self.loss_fn(outputs, y)
        return loss, outputs, y

    def configure_optimizers(self):
        # Only the trainable parameters (linear probe: the head); the head has its own lr.
        lr = self.hparams.learning_rate
        encoder = [p for p in self.encoder.parameters() if p.requires_grad]
        groups = [{"params": self.head.parameters(), "lr": lr * self.hparams.head_lr_mult}]
        if encoder:
            groups.append({"params": encoder, "lr": lr})
        return OPTIMIZERS[self.hparams.optimizer](groups, lr=lr, weight_decay=self.hparams.weight_decay)


class SupervisedEncoder(EncoderClassifier):
    """The supervised baseline: EncoderClassifier with no loaded weights and nothing frozen.
    **ignored takes the hyperparameters load_from_checkpoint passes back."""

    def __init__(self, learning_rate, num_classes, latent_dim, backbone="small", label_smoothing=0.0, dropout=0.0,
                 weight_decay=0.0, optimizer="adamw", activation=None, channels=(32, 64), **ignored):
        super().__init__(learning_rate, num_classes, latent_dim, encoder_path=None, freeze_encoder=False,
                         backbone=backbone, label_smoothing=label_smoothing, dropout=dropout, weight_decay=weight_decay,
                         optimizer=optimizer, activation=activation, channels=channels)


class SimCLR(pl.LightningModule):
    """The course SimCLR (lec4-lec6): a contrastive loss on z = g(f(x)) of two views of each image.

    f is build_encoder (small or resnet18), the same as the DAE's, so the saved encoder file works
    with the k-NN and EncoderClassifier as is. There is no decoder; g, the projector, is dropped after pretraining.
    loss_name: "nt_xent" and "dcl" use temperature, "triplet" uses margin.
    """

    def __init__(self, learning_rate, latent_dim, projector_dim=128, temperature=0.07, margin=0.2,
                 loss_name="nt_xent", weight_decay=0.0, backbone="small", activation=None, channels=(32, 64),
                 optimizer="adamw", scheduler="none"):
        super().__init__()
        self.save_hyperparameters()  # the arguments -> self.hparams
        if loss_name not in CONTRASTIVE_LOSSES:
            raise ValueError(f"unknown loss {loss_name!r}, use one of {CONTRASTIVE_LOSSES}")

        self.encoder = build_encoder(latent_dim, backbone, activation, channels)  # the same f as the DAE
        # g(h): Linear -> ReLU -> Linear, with a 4x wider hidden layer (as in the course)
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),  # [B, latent_dim] -> [B, 4 * projector_dim]
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),  # [B, 4 * projector_dim] -> [B, projector_dim]
        )

    def forward(self, x):
        h = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
        # g in float32: nothing bounds the scale of z, and late in training it passes the fp16 limit (inf, then NaN)
        with torch.autocast(self.device.type, enabled=False):
            return self.projector(h.float())  # [B, latent_dim] -> [B, projector_dim]

    def training_step(self, batch, batch_idx):
        loss = self._common_step(batch, "train")
        if batch_idx % 100 == 0:
            (xi, xj), _ = batch
            self._log_views(xi, xj)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # dataloader_idx 1 is the test set, for the test curve only
        return self._common_step(batch, "testcurve" if dataloader_idx == 1 else "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def _common_step(self, batch, mode):
        (xi, xj), _ = batch  # two views, each [B, 3, 64, 64]; the label is unused
        z1, z2 = self(xi), self(xj)

        if self.hparams.loss_name == "nt_xent":
            loss = nt_xent_loss(z1, z2, self.hparams.temperature)
        elif self.hparams.loss_name == "triplet":
            loss = triplet_loss(z1, z2, self.hparams.margin)
        else:
            loss = dcl_loss(z1, z2, self.hparams.temperature)

        train = mode == "train"
        # add_dataloader_idx=False keeps the names "val_..." with two loaders
        self.log(f"{mode}_loss", loss, on_step=train, on_epoch=True, prog_bar=mode != "testcurve", add_dataloader_idx=False)
        stats = self._pair_stats(z1, z2)
        if not train:
            # The assignment's checks on the embeddings: alignment, uniformity, per-dimension std of z_hat (collapse -> 0)
            z1, z2 = z1.detach().float(), z2.detach().float()
            z_hat = F.normalize(torch.cat([z1, z2]), dim=-1)
            stats.update(alignment=alignment(z1, z2), uniformity=uniformity(z_hat), z_std=z_hat.std(dim=0).mean())
        self.log_dict({f"{mode}_{name}": value for name, value in stats.items()},
                      on_step=train, on_epoch=True, add_dataloader_idx=False)
        return loss

    def _pair_stats(self, z1, z2):
        """Scalars for TensorBoard, from the course. They are not part of the loss."""
        z1 = F.normalize(z1.detach(), dim=-1)
        z2 = F.normalize(z2.detach(), dim=-1)
        # Cosine similarity of every anchor in z1 with every view in z2.
        pair = torch.mm(z1, z2.t())  # [B, B]
        eye = torch.eye(pair.shape[0], dtype=torch.bool, device=pair.device)
        n_negatives = pair.shape[0] * (pair.shape[0] - 1)
        stats = {
            "pos_sim": pair.diag().mean(),
            "neg_sim": pair.masked_fill(eye, 0).sum() / n_negatives,
        }

        if self.hparams.loss_name in ("nt_xent", "dcl"):
            # Rank of the matching view among the other 2B - 1 rows. 0 means it is the nearest.
            out = torch.cat([z1, z2], dim=0)
            sim = torch.mm(out, out.t())
            n = sim.shape[0]
            self_mask = torch.eye(n, dtype=torch.bool, device=sim.device)
            index = torch.arange(n, device=sim.device)
            positive = sim[index, (index + n // 2) % n]
            rank = ((sim > positive.unsqueeze(1)) & ~self_mask).sum(dim=1)
            stats["acc_top1"] = (rank == 0).float().mean()
            stats["acc_top5"] = (rank < 5).float().mean()
            stats["acc_mean_pos"] = (rank + 1).float().mean()
        else:
            # Share of negatives that still violate the margin.
            dist = (2 - 2 * pair).clamp(min=0)
            positive = dist.diag().unsqueeze(1)
            violate = (positive - dist + self.hparams.margin > 0) & ~eye
            stats["active"] = violate.float().sum() / (~eye).float().sum()
        return stats

    def _log_views(self, xi, xj):
        """Top row: xi. Bottom row: xj."""
        if self.logger is None:
            return
        n = min(8, xi.size(0))
        images = torch.cat([xi[:n], xj[:n]]).detach().float().cpu()
        grid = torchvision.utils.make_grid(images, nrow=n, normalize=True)  # rescaled to [0, 1] for display
        self.logger.experiment.add_image("contrastive_views", grid, self.global_step)

    # the same optimizer and scheduler as the DAE (the hparams have the same names)
    configure_optimizers = DenoisingAutoEncoder.configure_optimizers
