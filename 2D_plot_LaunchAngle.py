import plotly.express as px
import pandas as pd
import matplotlib.pyplot as plt
from pybaseball import statcast
import numpy as np
from pybaseball import cache # Locally defined things
from helper_functions import scrub_stringers
from feature_builder import *
from mpl_toolkits import mplot3d
import seaborn as sns


if True:#data_launch_sprint_scatter_plot_LR_stand
      read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
      save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

      train_year = str("data_2019to2022") # data 2019to2022
      globals()['data_'+train_year] = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")

            # colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']


      dict_events = {0:'field_out', 1:'single', 2:'double', 3:'triple', 4:'home_run'}
      globals()['data_'+str(train_year)] = globals()['data_'+str(train_year)].replace({"events": dict_events})
      color_label = {"field_out": "#2F5597", "single": "#548235", "double":"#BF9000", "triple":"#A37BC7", "home_run":"#C00000"}


      fig = plt.figure(figsize=(16,10))
      sns.boxplot(y="launch_angle", x="events",
                  data= globals()['data_'+train_year],
                  palette=color_label,
                  order=['field_out', 'single', 'double', 'triple', 'home_run'])
      # plt.legend(['field_out', 'single', 'double', 'triple', 'home_run'], bbox_to_anchor=(1.0, 1.0), fontsize=8)
  
      
      plt.xlabel('events',fontsize = 14)
      plt.xticks(fontsize = 14)
      plt.ylabel('launch_angle(°)',fontsize = 14)
      plt.yticks(fontsize = 14)
      plt.title('Launch Angle versus Events (L/R stand)',fontsize = 14)
      # plt.show()
      plt.savefig(save_folder_path +train_year+"_LaunchAngle_events", bbox_inches='tight',dpi=300)
