#Now we create a simplified object detection algorithm for our purpose
import pandas as pd
import numpy as np
from PIL import Image
from statistics import mode

# Get a test data point
#img_datapath = 'CharacterClassification\\data\\2025-08-25\\0_digit\\img0.png'


def bbox_generation(filepath):
    #Get the image as a ndarray
    img = Image.open(filepath).convert('L')
    img_array = np.asarray(img)
    #figure out what is the most frequent value
    #This is our background color
    back_color = mode(img_array.ravel())

    #Now we figure out which is the max/min positions of img_array that don't have this background color
    char_rows = [n for n,row in enumerate(img_array) if not all(row==back_color)]
    char_cols = [n for n,row in enumerate(img_array.T) if not all(row==back_color)]

    #bbox format: list with [x_min,y_min,x_max,y_max]
    bbox = [min(char_cols)-2,min(char_rows)-2,max(char_cols)+2,max(char_rows)+2]
    return(bbox)

#bbox_generation(img_datapath)