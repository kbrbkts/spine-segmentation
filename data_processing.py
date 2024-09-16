import torch
import torchvision
from skimage.util import img_as_ubyte
import numpy as np

from torchvision import transforms
from torchvision.transforms import v2
import torchvision.transforms.functional as TF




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
        transforms.Resize((512, 512)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=8)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        transforms.Lambda(call_contrast),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])
    return transform(img)

def preprocess_labels(img: torch.tensor):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        #transforms.Lambda(lambda img: crop_bottom(img, 0.02)),
        transforms.Resize((512, 512)),
        #transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=8)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        # transforms.Lambda(lambda x: transforms.functional.dilate(x, kernel_size=20)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Lambda(lambda image_tensor : torch.where(image_tensor >= 0.5, 1., 0.))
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

def centercrop (input, label):
    
    input_cropped = torchvision.transforms.functional.center_crop(input, output_size = [3100, 1100])
    label_cropped = torchvision.transforms.functional.center_crop(label, output_size = [3100, 1100])

    resize = v2.Resize(size=(5050, 1400))
    image = resize(input_cropped)
    mask = resize(label_cropped)

    return image, mask

def flip(input, label, probability=1.0):
    
    
    tran = v2.Compose([
        transforms.ToTensor(),
        v2.RandomHorizontalFlip(p=probability),
        transforms.Grayscale(num_output_channels=3),
        
        transforms.ToPILImage()

    ])
    image = tran(input)
    mask = tran(label)

    return image, mask



def randomcrop (input, label):


    i, j, h, w = v2.RandomCrop.get_params(input, output_size=(3000, 1100))
    image = TF.crop(input, i, j, h, w)
    mask = TF.crop(label, i, j, h, w)
    resize = v2.Resize(size=(5050, 1400))
    image1 = resize(image)
    mask1 = resize(mask)
    
    return image1, mask1




def alltransforms(image, label):
    
    image = v2.ToPILImage()(image)
    label = v2.ToPILImage()(label)
    
    
    image, label = flip(image, label)
    image, label = randomcrop(image, label)
    
    
    image = v2.Resize((512, 512))(image)
    label = v2.Resize((512, 512))(label)

    
    image = v2.Lambda(call_contrast)(image)
    label = v2.Lambda(call_contrast)(label)

    image = v2.Grayscale(num_output_channels=3)(image)
    label = v2.Grayscale(num_output_channels=1)(label)
    
    image = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])(image)
    label = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])(label)
    

    return image, label
