from torch.utils.data import DataLoader
from unet import UNet
from data_loading import XRayDataset
import lightning as L
import pathlib
import torch
import data_processing
import numpy as np
from lightning.pytorch.callbacks import TQDMProgressBar
from torchvision import transforms
import matplotlib.pyplot as plt
from lightning.pytorch.loggers import TensorBoardLogger
import lightning as L
import skimage as ski
import worker_seed
import argparse
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Python script to train UNet for spine segmentation")
    parser.add_argument("--expt_name", type=str, help="The name of the experiment.")
    parser.add_argument("--lr", type=float, default=1e-4, help="The learning rate.")
    parser.add_argument("--max_epochs", type=int, default=50, help="The number of maximum epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="The batch size.")
    
    args = parser.parse_args()

    g = torch.Generator()
    g.manual_seed(0)
    
    LOGS_DIR = "./tb_logs"
    EXPT_NAME = args.expt_name
    CKPT_DIR = LOGS_DIR + "/" + EXPT_NAME + "/checkpoints"

    logger = TensorBoardLogger(LOGS_DIR, name=EXPT_NAME)

    xray_dataset_training = XRayDataset(pathlib.Path.cwd() / "mixeddata",
                               data_processing.preprocess_inputs,
                               data_processing.preprocess_labels)
    xray_dataset_validation = XRayDataset(pathlib.Path.cwd() / "mixeddata" / "validation",
                               data_processing.preprocess_inputs,
                               data_processing.preprocess_labels)
    
    train_dataloader = DataLoader(xray_dataset_training,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  num_workers=7,
                                  worker_init_fn=worker_seed.seed_worker,
                                  generator=g,)
    val_dataloader = DataLoader(xray_dataset_validation, batch_size=1, shuffle=False)

    model = UNet(lr=args.lr)

    checkpoint_callback = ModelCheckpoint(save_top_k=2, monitor="val_loss")
    
    trainer = L.Trainer(default_root_dir=CKPT_DIR,
                    logger=logger,
                    callbacks=[TQDMProgressBar(refresh_rate=10),
                               checkpoint_callback,
                               EarlyStopping(monitor="val_loss", mode="min")],
                    max_epochs=args.max_epochs,
                    log_every_n_steps=1)
    trainer.fit(model,
            train_dataloader,
            val_dataloader)