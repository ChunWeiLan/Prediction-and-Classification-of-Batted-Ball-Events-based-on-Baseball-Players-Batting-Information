import pandas as pd
import matplotlib.pyplot as plt
from pybaseball import statcast
import numpy as np
from pybaseball import cache # Locally defined things
from helper_functions import scrub_stringers
from feature_builder import *

if __name__ == '__main__':
    if False: #download_data
        cache.enable() #To facilitate faster data retrieval for repeated calls, a local data cache may be used to save a local copy of the requested data. By default the cache is disabled so as to respect a user's potential desire to not have their hard drive space used without their permission. However, enabling the cache is simple.Cache can be turned on by including the pybaseball.cache module and enabling the cache option like so:
        year_list = [2019, 2020, 2021, 2022, 2023]
        saveDir_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\raw_data\\")
        download_data = True
        for year in year_list:
            if download_data:
                data = statcast(start_dt=str(year)+'-01-01', end_dt=str(year)+'-12-31')
                print(data)
                data.to_csv(saveDir_path + str(year) + "_data_raw.csv")
                data.reset_index().to_feather(saveDir_path + str(year) + "_data_raw.feather")
    ''''''
    ''''''
    if False: #1st_preprocessing_data => get_features/targets we need

        def add_spray_angle(df):
            df["spray_angle"] = np.arctan((df["hc_x"]-125.42)/(198.27-df["hc_y"]))*180/np.pi*.75
            return df

        def add_sprint_speed(df, path):
            sprint_speeds = pd.read_csv(path)
            sprint_speeds = sprint_speeds[["player_id","sprint_speed"]]
            return_df = df.merge(sprint_speeds, how="left", left_on="batter", right_on="player_id")
            return_df["sprint_speed"] = return_df["sprint_speed"].fillna(return_df["sprint_speed"].mean())
            return return_df
        
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\raw_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\1st_preprocessing_data\\")

        year_list = [2019, 2020, 2021, 2022, 2023]
        for year in year_list:
            data = pd.read_feather(read_folder_path + str(year) +"_data_raw.feather")
            data = add_spray_angle(data)
            data = add_sprint_speed(data, read_folder_path + str(year) +"_sprint_speed.csv")
            #_sprint_speed.csv => download from https://baseballsavant.mlb.com/sprint_speed_leaderboard

            scrub_data = scrub_stringers(data)
            events_targets = ["field_out", "single", "double",  "triple", "home_run"]
            events_targets_df = scrub_data[scrub_data['events'].isin(events_targets)]
            events_targets_df = events_targets_df[["game_year",
            "zone", "stand", "sprint_speed", "spray_angle","launch_speed", "launch_angle",
            "launch_speed_angle", "events"]]

            events_targets_df = events_targets_df.dropna(axis=0) #刪除有缺漏的rows
            events_targets_df.to_csv(save_folder_path + str(year)+"_1st_preprocessing_data.csv", index=False)
            events_targets_df.reset_index().to_feather(save_folder_path + str(year)+"_1st_preprocessing_data.feather")

            data = pd.read_feather(save_folder_path + str(year)+"_1st_preprocessing_data.feather")
            print(year)
            print(data.head())
            print("="*50)
    ''''''
    ''''''
    if False: #2st_preprocessing_data => change string to value for coding

        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\1st_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        year_list = [2019, 2020, 2021, 2022, 2023]
        for year in year_list:
            globals()['data_'+str(year)] = pd.read_feather(read_folder_path + str(year) +"_1st_preprocessing_data.feather")

            dict_events = {'field_out': 0, 'single': 1, 'double': 2, 'triple':3, 'home_run':4}
            globals()['data_'+str(year)] = globals()['data_'+str(year)].replace({"events": dict_events})
            dict_stand = {'L': -1, 'R': 1}
            globals()['data_'+str(year)] = globals()['data_'+str(year)].replace({"stand": dict_stand})

            globals()['data_'+str(year)].to_csv(save_folder_path + str(year)+"_2nd_preprocessing_data.csv", index=False)
            globals()['data_'+str(year)].reset_index().to_feather(save_folder_path + str(year)+"_2nd_preprocessing_data.feather")

            globals()['data_'+str(year)] = pd.read_feather(save_folder_path + str(year)+"_2nd_preprocessing_data.feather")
            print(globals()['data_'+str(year)])

        data_2019to2022 = pd.concat([data_2019, data_2020, data_2021, data_2022], axis=0)
        data_2019to2022 = data_2019to2022[["index","game_year","zone","stand","sprint_speed", "spray_angle","launch_speed","launch_angle","launch_speed_angle","events"]]
        data_2019to2022.to_csv(save_folder_path +"data_2019to2022_2nd_preprocessing_data.csv", index=False) 
        data_2019to2022.reset_index().to_feather(save_folder_path +"data_2019to2022_2nd_preprocessing_data.feather")

    ''''''
    if False:#just pre-test for each year data
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

        for train_year in [2019, 2020, 2021, 2022, 2023]: # data_2023 for test don't use it
            globals()['data_'+str(train_year)] = pd.read_feather(read_folder_path + str(train_year) +"_2nd_preprocessing_data.feather")
            print('read_feather:', 'data_'+str(train_year))
            print("*"*50)
            
            for zone in range(1, 14+1): #zones: 1~14
                filter_zone = globals()['data_'+str(train_year)]["zone"].isin([zone])
                print("-"*50)

                for event in [0, 1, 2, 3, 4]: 
                #'field_out': 0, 'single': 1, 'double': 2, 'triple':3, 'home_run':4
                    filter_event = globals()['data_'+str(train_year)]["events"].isin([event])

                    globals()['data_'+str(train_year)+'_zone'+str(zone)+'_event'+str(event)] = \
                        globals()['data_'+str(train_year)][filter_zone & filter_event].shape[0]

                    print('data_'+str(train_year)+'_zone'+str(zone)+'_event'+str(event)+' is '+\
                         str(globals()['data_'+str(train_year)+'_zone'+str(zone)+'_event'+str(event)]))


            globals()['DataFrame_'+str(train_year)+'_zones_events'] = \
                pd.DataFrame({}, \
                             index=["field_out(0)", "single(1)", "double(2)", "triple(3)", "home_run(4)"])
            globals()['DataFrame_'+str(train_year)+'_zones_events'].index.name = 'events'

            for zone in range(1, 14+1):
                globals()['DataFrame_'+str(train_year)+'_zones_events']['zone'+str(zone)] = \
                    [globals()['data_'+str(train_year)+'_zone'+str(zone)+'_event'+str(event)] \
                                for event in range(0, 4+1)]

            del globals()['DataFrame_'+str(train_year)+'_zones_events']["zone10"]

            globals()['DataFrame_'+str(train_year)+'_zones_events'].to_csv\
                (save_folder_path + str('DataFrame_'+str(train_year)+'_zones_events') + ".csv")
            
            globals()['DataFrame_'+str(train_year)+'_zones_events'].reset_index().to_feather\
                (save_folder_path + str('DataFrame_'+str(train_year)+'_zones_events') + ".feather")

            # buffer = pd.read_feather(save_folder_path + 'DataFrame_'+str(train_year)+'_zones_events.feather')
            # # print(buffer)

            DataFrame_zones_events = globals()['DataFrame_'+str(train_year)+'_zones_events']\
                [["zone1", "zone2", "zone3", "zone4", "zone5", "zone6", "zone7" ,"zone8", "zone9"]]
    
            # fig = plt.figure(figsize=(10,10))
            colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']
            DataFrame_zones_events.iloc[:, ::-1].transpose().\
                apply(lambda x: x*100/sum(x), axis=1).\
                plot(kind="barh", stacked=True, color = colors_colunms, figsize=(16,10))

            plt.legend(bbox_to_anchor=(1.0, 1.0), fontsize=8)
            plt.title("Hitting Zones versus Events")
            plt.xlabel("Percentage (%)")
            plt.ylabel("Events")
            # plt.show()
            plt.savefig(save_folder_path +"DataFrame_"+str(train_year)+"_zones_events", bbox_inches='tight',dpi=300)


    if False:#data_2019to2022_zones_events_LR_stand
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

        train_year = str("data_2019to2022") # data_2023 for test don't use it
        globals()['data_'+train_year] = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")
        print('read_feather:', 'data_'+train_year)
        print("*"*50)
        
        for zone in range(1, 14+1): #zones: 1~14
            filter_zone = globals()['data_'+train_year]["zone"].isin([zone])
            print("-"*50)

            for event in [0, 1, 2, 3, 4]: 
            #'field_out': 0, 'single': 1, 'double': 2, 'triple':3, 'home_run':4
                filter_event = globals()['data_'+train_year]["events"].isin([event])

                globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)] = \
                    globals()['data_'+train_year][filter_zone & filter_event].shape[0]

                print('data_'+train_year+'_zone'+str(zone)+'_event'+str(event)+' is '+\
                        str(globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)]))


        globals()['DataFrame_'+train_year+'_zones_events'] = \
            pd.DataFrame({}, \
                            index=["field_out(0)", "single(1)", "double(2)", "triple(3)", "home_run(4)"])
        globals()['DataFrame_'+train_year+'_zones_events'].index.name = 'events'

        for zone in range(1, 14+1):
            globals()['DataFrame_'+train_year+'_zones_events']['zone'+str(zone)] = \
                [globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)] \
                            for event in range(0, 4+1)]

        del globals()['DataFrame_'+train_year+'_zones_events']["zone10"]

        globals()['DataFrame_'+train_year+'_zones_events'].to_csv\
            (save_folder_path + str(train_year+'_zones_events_LR_stand') + ".csv")
        
        globals()['DataFrame_'+train_year+'_zones_events'].reset_index().to_feather\
            (save_folder_path + str(train_year+'_zones_events_LR_stand') + ".feather")

        # buffer = pd.read_feather(save_folder_path + 'DataFrame_'+train_year+'_zones_events.feather')
        # # print(buffer)

        DataFrame_zones_events = globals()['DataFrame_'+train_year+'_zones_events']\
            [["zone11", "zone12", 
              "zone1", "zone2", "zone3", 
              "zone4", "zone5", "zone6", 
              "zone7", "zone8", "zone9",
              "zone13", "zone14", 
              ]]

        # fig = plt.figure(figsize=(10,10))
        colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']
        DataFrame_zones_events.iloc[:, ::-1].transpose().\
            apply(lambda x: x*100/sum(x), axis=1).\
            plot(kind="barh", stacked=True, color = colors_colunms, figsize=(16,10))

        plt.legend(bbox_to_anchor=(1.0, 1.0), fontsize=8)
        plt.title("Hitting Zones versus Events (L/R stand)")
        plt.xlabel("Percentage (%)")
        plt.ylabel("Events")
        # plt.show()
        plt.savefig(save_folder_path +train_year+"_zones_events_LR_stand", bbox_inches='tight',dpi=300)

    if True:#data_2019to2022_zones_events_L or R_stand
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")

        train_year = str("data_2019to2022") # data_2022 for test don't use it
        globals()['data_'+train_year] = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")
        print('read_feather:', 'data_'+train_year)
        print("*"*50)

        for stand in [-1, 1]: #stand: -1(L) / 1(R)
            filter_stand = globals()['data_'+train_year]["stand"].isin([stand])
            print("."*50)
            if stand == -1: stand_str = "L"
            elif stand == 1: stand_str = "R"

            for zone in range(1, 14+1): #zones: 1~14
                filter_zone = globals()['data_'+train_year]["zone"].isin([zone])
                print("-"*50)

                for event in [0, 1, 2, 3, 4]: 
                #'field_out': 0, 'single': 1, 'double': 2, 'triple':3, 'home_run':4
                    filter_event = globals()['data_'+train_year]["events"].isin([event])

                    globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)] = \
                        globals()['data_'+train_year][filter_zone & filter_event & filter_stand].shape[0]

                    print('data_'+train_year+'_zone'+str(zone)+'_event'+str(event)+' is '+\
                            str(globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)]))


            globals()['DataFrame_'+train_year+'_zones_events'] = \
                pd.DataFrame({}, \
                                index=["field_out(0)", "single(1)", "double(2)", "triple(3)", "home_run(4)"])
            globals()['DataFrame_'+train_year+'_zones_events'].index.name = 'events'

            for zone in range(1, 14+1):
                globals()['DataFrame_'+train_year+'_zones_events']['zone'+str(zone)] = \
                    [globals()['data_'+train_year+'_zone'+str(zone)+'_event'+str(event)] \
                                for event in range(0, 4+1)]

            del globals()['DataFrame_'+train_year+'_zones_events']["zone10"]

            globals()['DataFrame_'+train_year+'_zones_events'].to_csv\
                (save_folder_path + str(train_year+'_zones_events_'+stand_str+'_stand') + ".csv")
            
            globals()['DataFrame_'+train_year+'_zones_events'].reset_index().to_feather\
                (save_folder_path + str(train_year+'_zones_events_'+stand_str+'_stand') + ".feather")

            # buffer = pd.read_feather(save_folder_path + 'DataFrame_'+train_year+'_zones_events.feather')
            # # print(buffer)

            DataFrame_zones_events = globals()['DataFrame_'+train_year+'_zones_events']\
                [["zone11", "zone12", 
                "zone1", "zone2", "zone3", 
                "zone4", "zone5", "zone6", 
                "zone7", "zone8", "zone9",
                "zone13", "zone14", 
                ]]
            # fig = plt.figure(figsize=(10,10))
            colors_colunms = ['#2F5597', '#548235', '#BF9000', '#A37BC7', '#C00000']
            DataFrame_zones_events.iloc[:, ::-1].transpose().\
                apply(lambda x: x*100/sum(x), axis=1).\
                plot(kind="barh", stacked=True, color = colors_colunms, figsize=(16,10))

            plt.legend(bbox_to_anchor=(1.0, 1.0), fontsize=8)
            plt.title("Hitting Zones versus Events (" + stand_str + " stand)")
            plt.xlabel("Percentage (%)")
            plt.ylabel("Events")
            # plt.show()
            plt.savefig(save_folder_path +train_year+"_zones_events_"+stand_str+"_stand", bbox_inches='tight',dpi=300)

        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\fliter_statistics\\")
        for n in ["L", "R", "LR"]:
            buffer = pd.read_feather(read_folder_path +"data_2019to2022_zones_events_" + n + "_stand.feather")
            print(buffer)
            print()

        # data_2017to2021 = pd.concat([data_2017, data_2018, data_2019, data_2020, data_2021], axis=0)
        # data_2017to2021 = data_2017to2021[["game_year",
        # "zone", "stand", "spray_angle","launch_speed", "launch_angle",
        # "launch_speed_angle", "events"]]
        
        # plot a Stacked Bar Chart using matplotlib

    # data_2017to2021["zone"]


    # fig = plt.figure(figsize=(10,10))
    # g = sns.scatterplot(x='launch_speed', y='launch_angle', hue='events', 
    #         data=target_df,hue_order=targets, markers={"s": 10, "alpha" : 0.5},ax=plt.gca())
    # sns.despine()
    # plt.ylabel("Launch Angle", fontsize=14)
    # plt.xlabel("Launch Speed", fontsize=14)

    # handles, labels = plt.gca().get_legend_handles_labels()
    # fixtargets = [t.replace("_"," ").capitalize() for t in targets]
    # print(fixtargets)
    # plt.legend(handles=handles[0:],labels=fixtargets, bbox_to_anchor=(1.01, 1), loc=2, borderaxespad=0., fontsize=15, frameon=False)
    # plt.gca().tick_params(axis='both', which='major', labelsize=12)
    # plt.savefig("2018_results", bbox_inches='tight',dpi=300)