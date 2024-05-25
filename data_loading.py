from torch.utils.data import Dataset, DataLoader
import pathlib
from torchvision.io import read_image, ImageReadMode
from torchvision import transforms
import posixpath
from data_processing import alltransforms
import data_processing


class XRayDataset(Dataset):
    def __init__(self, data_path: pathlib.Path, transform_inputs, transform_labels):
       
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
        return self.images[idx], self.labels[idx]


class XRayDataset2(Dataset):
    def __init__(self, data_path: pathlib.Path, transform_inputs, transform_labels):
       
        self.images = []
        self.labels = []

        png_filenames = [str(file_path) for file_path in sorted(data_path.glob("*.jpg"),
                                                                key = lambda i: (len(posixpath.basename(i)), i)) if file_path.is_file()]
        self.files = [f for f in png_filenames if 'label' not in f]

        self.transform_inputs = transform_inputs
        self.transform_labels = transform_labels
        
        # for png_filename in png_filenames:
        #      if "label" in png_filename:
        #          self.labels.append(transform_labels(read_image(png_filename)))
        #      else:
        #          self.images.append(transform_inputs(read_image(png_filename)))
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        image = self.transform_inputs(read_image(f))
        label = self.transform_labels(read_image(f.replace(".jpg", "_label.jpg")))
        return image, label


class sampledata(Dataset):
    def __init__(self, data_path: pathlib.Path):
  
        self.images = []
        self.labels = []

        png_filenames = [str(file_path) for file_path in sorted(data_path.glob("*.jpg"),
                                                                key = lambda i: (len(posixpath.basename(i)), i)) if file_path.is_file()]
        for png_filename in png_filenames:
             if "label" in png_filename:
                 self.labels.append(read_image(png_filename))
             else:
                 self.images.append(read_image(png_filename))
      


        
        
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return alltransforms(self.images[idx], self.labels[idx])


