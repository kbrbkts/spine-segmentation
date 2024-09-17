from ultralytics import YOLO
import torch
from PIL import Image
from torchvision.transforms import v2
import torchvision.transforms as T
import glob
import os
import posixpath
import cv2
import pathlib
import PIL
from unet import UNet
import data_processing
import numpy as np
import loss
from numpy import asarray
from scipy import interpolate


def add_margin(pil_img, top, right, bottom, left, color):
    width, height = pil_img.size
    new_width = width + right + left
    new_height = height + top + bottom
    result = Image.new(pil_img.mode, (new_width, new_height), color)
    result.paste(pil_img, (left, bottom))
    return result



def run_inference_yolo(source):
   
    model = YOLO("yolov8n.yaml") 
    model = YOLO("/Users/kubra/Desktop/thesis/spine-segmentation/code/runs/detect/train/weights/best.pt")
    
    result = model.predict(source, save=True, conf=0.5)
    boxes = result[0].boxes.xywhn.tolist()
    bbox = boxes[0]
    image_name = Image.open(source)
    filename = os.path.basename(image_name.filename)  

    tens = cv2.imread(source) 

    image_width = tens.shape[1]
    image_height = tens.shape[0] 
    
    x_center = bbox[0]
    y_center = bbox[1]
    width = bbox[2]
    height = bbox[3]

    w = width * image_width
    h = height * image_height
    end_point0 = int((x_center * image_width) - (w/2))
    end_point1 = int((y_center * image_height) - (h/2))
    start_point0 = int(w + end_point0)
    start_point1 = int(h + end_point1)

    cropped_image1 = tens[end_point1:start_point1, end_point0:start_point0]
    cropped = Image.fromarray(cropped_image1)
    resize = v2.Resize(size=(1024, 512)) 
    cropped_image2 = resize(cropped)
    im_new = add_margin(cropped_image2, 0, 256, 0, 256, (0, 0, 0))
    cropped_image = asarray(im_new)    
    

    cropped_image_width = cropped_image1.shape[1]
    cropped_image_height = cropped_image1.shape[0] 
    
    x1 = end_point0
    y1 = end_point1
    x2 = image_width - start_point0
    y2 = image_height - start_point1
    

    return im_new, [cropped_image_width, cropped_image_height, x1, y1, x2, y2], filename 

    
def unet_inference(img, filename):
    checkpoint = torch.load("/Users/kubra/Desktop/thesis/spine-segmentation/code/ckp/epoch=281-step=35814.ckpt",
                       map_location=torch.device('cpu'))
    loaded = UNet(loss.Loss)
    loaded.load_state_dict(checkpoint["state_dict"])
    model = loaded.eval()
    image = T.functional.pil_to_tensor(img)
    im = data_processing.preprocess_inputs(image)
    sample_input = im
    sample_input_filename = filename
    model.eval()
    with torch.no_grad():
        predictions = model.forward(sample_input.unsqueeze(0))

    input = data_processing.resize_to_roughy_input_size(sample_input.squeeze()).permute(1, 2, 0)
    prediction = data_processing.postprocess(data_processing.resize_to_roughy_input_size(predictions.squeeze()))

    return prediction, filename


def post_process_predictions(source, prediction, data):
    w = data[0]
    h = data[1]
    x1 = data[2]
    y1 = data[3]
    x2 = data[4]
    y2 = data[5]
    original_image = cv2.imread(source)
    prediction = prediction.astype(np.uint8) 
    prediction = cv2.cvtColor(prediction, cv2.COLOR_GRAY2BGR) 
    as_image = T.ToPILImage()
    image = as_image(prediction)
    resize = v2.Resize(size=(512, 512))
    im1 = resize(image)
    resize2 = v2.Resize(size=(1024, 1024))
    im2 = resize2(im1)
    im_new1 = add_margin(im2, 0, -256, 0, -256, (0,))
    resize3 = v2.Resize(size=(h, w))
    im_new2 = resize3(im_new1)
    im_pad = add_margin(im_new2, y2, x2, y1, x1, (0,))

    image_array = np.array(im_pad)
    im_arr = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)

    ret, thresh = cv2.threshold(im_arr, 127, 255, 0)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1 )


    s=[]
    for cn in contours:
        s.append(cv2.contourArea(cn))
        
    median = np.median(s)

    abs_dev =[]
    for x in s:
        ad = abs(x - median) 
        abs_dev.append(ad)
        
    mad = np.median(abs_dev)
    


    contours2 = []
    for cnt in contours:
      if cv2.contourArea(cnt) >= mad:
          contours2.append(cnt)


    centroids = []
    for cnt in contours2:
      if cv2.contourArea(cnt) > 0:  
        M = cv2.moments(cnt)
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        centroids.append((cX, cY))

    x = []
    y = []

    for i in centroids:
      x.append(i[0])
      y.append(i[1])

    data = np.array((x,y))

    
    thickness = 15
    color = (255, 0, 0)  

    
    
    tck,u = interpolate.splprep(data, s=100, k=3)
    
    unew = np.arange(0, 1.01, 0.001)
    
    out = interpolate.splev(unew, tck)
    
    d= []
    for a, b in zip(out[0], out[1]):
        st = int(a)
        en = int(b)
        d.append([st,en])

   

    for i in range(len(d) - 1):
        start_point = d[i]
        end_point = d[i + 1]
  
        cv2.line(original_image, start_point, end_point, color, thickness)
        trans = T.ToPILImage()
        output = trans(original_image)

    
    return output



def final(source):
    image, data, filename = run_inference_yolo(source[0])
    prediction, filename  = unet_inference(image, filename)
    im = post_process_predictions(source[0], prediction, data)

    return im








   