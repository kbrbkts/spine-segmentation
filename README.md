# spine-segmentation

# Versions

- Python: 3.11.7
- The rest can be found in requirements.txt

# Notebooks

- Centercropped_vs_Yolo_Dice.ipynb: comparison between the U-Net models trained on differently preprocessed training datasets.
- Model_Comparison_Dice.ipynb: comparison between the U-Net and the U-Net++ models (in terms of DSC)
- Yolo_effect_of_increasing_training_data.ipynb: comparison between the U-Net models trained on different size training datasets (in terms of DSC)
- YOLO_vs_Centercropped_RMSE.ipynb: RMSE of the internal spinal lines estimated on the images predicted by the U-Net model trained on the centercropped images.
- Yolo_vs_Yolo_Aug.ipynb: comparison between the U-Net models trained on augmented and non-augmented training datasets.
- yolov8-train.ipynb: train the yolov8 model with a custom dataset.
- yolov8_predict: run prediction with the checkpoint "ckp_yolo.pt"

# Training
Run the command in 

`python: train.py --expt_name="test1" --max_epochs=300 --batch_size=8 --lr=1e-3 --loss="Loss" --pretrained`
or https://colab.research.google.com/drive/1oWYwwA9b5whmZAai9m7ggsOjUWWGK6nR?usp=share_link. 

Requirements:
- use Mateusz Buda's ckp from the checkpoints folder(in the NAS) instead of "--pretrained"
- change the path to dataset on which training will be run
- make sure the following .py files are downloaded:
  - data_loading.py
  - data_processing.py
  - loss.py
  - unet.py
  - worker_seed.py
  


# Inference
Run the code in the notebook "inference_centercropped_based_model.ipynb" or "inference_yolo_based_model.ipynb".

Requirements:
- one of the ckpts -depending on the preprocessing method- from the checkpoints folder and introduce it in the notebook
- the dataset saved locally on which inference will be run

