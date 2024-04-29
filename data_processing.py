import torch
from skimage.util import img_as_ubyte
import numpy as np
from torchvision import transforms
from torchvision.transforms import v2


def crop_bottom(img, percent):
  """
  This function crops a percentage of the bottom of the image.

  Args:
      img (PIL Image): The image to be cropped.
      percent (float): The percentage of the bottom to crop (0.0 to 1.0).

  Returns:
      PIL Image: The cropped image.
  """
  height = img.height
  crop_height = int(height * percent)
  bbox = (0, 0, img.width, height - crop_height)
  return img.crop(bbox)

def call_contrast(img):
    
    return transforms.functional.adjust_contrast(img, contrast_factor = 2)
    
    


def preprocess_inputs(img: torch.tensor):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        #transforms.Lambda(lambda img: crop_bottom(img, 0.02)),
        transforms.Resize((1024, 1024)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=8)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        #transforms.Lambda(call_contrast),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])
    return transform(img)

def preprocess_labels(img: torch.tensor):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        #transforms.Lambda(lambda img: crop_bottom(img, 0.02)),
        transforms.Resize((1024, 1024)),
        #transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=8)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    return transform(img)

def postprocess(img: torch.tensor):
    img = img.cpu().numpy()  
    img = np.squeeze(img)  
    img = np.where(img < 0.5, 0, 255)
    return img

                        

def postprocess_during_training(img: torch.tensor):
    img = img.squeeze()
    img = torch.where(img < 0.5, 0, 255)
    return img

def resize_to_roughy_input_size(img: torch.tensor):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((1024, 512)),
        transforms.ToTensor()
    ])
    return transform(img)