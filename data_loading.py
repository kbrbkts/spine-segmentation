from torch.utils.data import Dataset, DataLoader
import pathlib
from torchvision.io import read_image, ImageReadMode
from torchvision import transforms
import posixpath


class XRayDataset(Dataset):
    def __init__(self, data_path: pathlib.Path, transform_inputs, transform_labels):
        # create:
        # - an array with all images from the directory 'img_dir'
        # - another array will all labels
        self.images = []
        self.labels = []

        png_filenames = [str(file_path) for file_path in sorted(data_path.glob("*.jpg"),
                                                                key = lambda i: (len(posixpath.basename(i)), i)) if file_path.is_file()]
        for png_filename in png_filenames:
             if "label" in png_filename:
                 self.labels.append(transform_labels(read_image(png_filename)))
             else:
                 self.images.append(transform_inputs(read_image(png_filename)))
        
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
      # get the image and the label from the array at index 'idx'.
        return self.images[idx], self.labels[idx]