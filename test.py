import pandas as pd
import os
label = pd.read_csv("final_homework/dataset/3dlabel/val.csv")
all_names = os.listdir("final_homework/dataset/data/val")
exist_names = label['filename']
i=0
for name in all_names:
    if(exist_names[i]!=name):
        print("delete"+name)
        os.remove("final_homework/dataset/data/val/"+name)
        
    
