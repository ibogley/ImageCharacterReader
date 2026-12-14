#Test Bbox generation function
import os
import numpy as np
import random
from ImageDetection.BboxDataGeneration import bbox_generation
from PIL import Image,ImageDraw
import matplotlib.pyplot as plt
#Final goal: get 10 elements from each class, then use those as our data points
#For each class, sample 10 numbers between 0 and 9999 without replacement

#Get classes
data_filepath = 'CharacterClassification/data/2025-08-25/'
classes = os.listdir(data_filepath)

#sample 3 numbers
sample_points = random.sample(range(10000),3)
sample_images = [f'img{n}.png' for n in sample_points]

for class_ in classes:
    for sample_image in sample_images:
        img_filepath = f"{data_filepath}/{class_}/{sample_image}"
        bbox = bbox_generation(img_filepath)['bbox']

        img = Image.open(img_filepath).convert('L')
        img_draw = ImageDraw.Draw(img)
        img_draw.rectangle(bbox)
        plt.imshow(img,cmap = 'grey')
        plt.title(class_)
        plt.show()