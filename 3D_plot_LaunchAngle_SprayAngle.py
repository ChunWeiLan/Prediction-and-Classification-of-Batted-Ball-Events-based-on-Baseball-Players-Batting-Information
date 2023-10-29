import plotly.express as px
import pandas as pd
import matplotlib.pyplot as plt
from pybaseball import statcast
import numpy as np
from pybaseball import cache # Locally defined things
from helper_functions import scrub_stringers
from feature_builder import *
from mpl_toolkits import mplot3d


if True:#data_launch_sprint_scatter_3Dplot_LR_stand
      read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
      save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

      train_year = str("data_2019to2022") # data 2019to2022
      globals()['data_'+train_year] = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")

      fig = plt.figure(figsize=(16,10))
      ax = fig.add_subplot()

      for event in [0, 1, 2, 3, 4]: 
            filter_event = globals()['data_'+train_year]["events"].isin([event])
            globals()['data_'+train_year+'_event'+str(event)] = \
            globals()['data_'+train_year][filter_event]
            
            # colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']
            if event==0: color_str='#2F5597'
            if event==1: color_str='#548235'
            if event==2: color_str='#BF9000'
            if event==3: color_str='#A37BC7'
            if event==4: color_str='#C00000'

            globals()['c' + str(event)] = ax.scatter\
                  (globals()['data_'+train_year+'_event'+str(event)]['spray_angle'].to_numpy(),\
                  #  globals()['data_'+train_year+'_event'+str(event)]['launch_speed'].to_numpy(),\
                   globals()['data_'+train_year+'_event'+str(event)]['launch_angle'].to_numpy(),\
                   color=color_str, alpha=0.7) #x y z
      
      plt.legend((c0, c1, c2, c3, c4),
                 ("field_out(0)", "single(1)", "double(2)", "triple(3)", "home_run(4)"),
                  bbox_to_anchor=(1.0, 1.0), fontsize = 14)
      
      plt.xlabel('spray_angle(°)',fontsize = 14)
      plt.xticks(fontsize = 14)
      plt.ylabel('launch_angle(°)',fontsize = 14)
      plt.yticks(fontsize = 14)
      plt.xlim([-80,80])  
      plt.ylim([-100,100])  
      plt.title('Launch Angle/Spray Angle versus Events (L/R stand)',fontsize = 14)
      # plt.show()
      plt.savefig(save_folder_path +train_year+"_LaunchAngle_SprayAngle_LR_stand_events", bbox_inches='tight',dpi=300)


if True:#data_zones_events_L or R_stand
      read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
      save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

      train_year = str("data_2019to2022") # data 2019to2022
      globals()['data_'+train_year] = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")

      fig = plt.figure(figsize=(16,10))
      ax = fig.add_subplot()

      for stand in [-1, 1]: #stand: -1(L) / 1(R)
        filter_stand = globals()['data_'+train_year]["stand"].isin([stand])
        if stand == -1: stand_str = "L"
        elif stand == 1: stand_str = "R"

        for event in [0, 1, 2, 3, 4]: 
                filter_event = globals()['data_'+train_year]["events"].isin([event])
                globals()['data_'+train_year+'_event'+str(event)] = \
                globals()['data_'+train_year][filter_event & filter_stand]
                
                # colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']
                if event==0: color_str='#2F5597'
                if event==1: color_str='#548235'
                if event==2: color_str='#BF9000'
                if event==3: color_str='#A37BC7'
                if event==4: color_str='#C00000'

                globals()['c' + str(event)] = ax.scatter\
                (globals()['data_'+train_year+'_event'+str(event)]['spray_angle'].to_numpy(),\
                #  globals()['data_'+train_year+'_event'+str(event)]['launch_speed'].to_numpy(),\
                globals()['data_'+train_year+'_event'+str(event)]['launch_angle'].to_numpy(),\
                color=color_str, alpha=0.7) #x y z
        
        plt.legend((c0, c1, c2, c3, c4),
                    ("field_out(0)", "single(1)", "double(2)", "triple(3)", "home_run(4)"),
                    bbox_to_anchor=(1.0, 1.0), fontsize = 14)
        
        plt.xlabel('spray_angle(°)',fontsize = 14)
        plt.xticks(fontsize = 14)
        plt.ylabel('launch_angle(°)',fontsize = 14)
        plt.yticks(fontsize = 14)
        plt.xlim([-80,80])  
        plt.ylim([-100,100])  
        plt.title("Spray Angle versus Events (" + stand_str + " stand)", fontsize = 14)
        plt.savefig(save_folder_path +train_year+"_LaunchAngle_SprayAngle_"+stand_str+"stand_events", bbox_inches='tight',dpi=300)
