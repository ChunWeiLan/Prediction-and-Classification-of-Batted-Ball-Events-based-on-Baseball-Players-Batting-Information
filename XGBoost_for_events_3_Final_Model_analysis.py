import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.utils import shuffle
import sklearn.linear_model 
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import seaborn as sn

if __name__ == '__main__':

    if True: #loading train data
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\XGBoost\\")


        train_year = str("data_2019to2022") # data_2023 for test don't use it
        df_train_year = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")
        
        # df_train_year = shuffle(df_train_year, random_state=0) #打亂
        df_train_year_feature = df_train_year[[\
                                    "zone","stand","sprint_speed",\
                                    "spray_angle","launch_speed","launch_angle"]]
                                
        df_train_year_label = df_train_year["events"]

        print("data_2019to2022 Dataframe feature shape", df_train_year_feature.shape)
        print("data_2019to2022 Dataframe label shape", df_train_year_label.shape)
        print()
        print("data_2019to2022 events percentage")
        print()
        print(df_train_year_label.value_counts())
        print("data_2019to2022 events count")
        print()
        print(df_train_year_label.value_counts(normalize=True))


        #######################


    if True: #0,1,2,3,4多分類  train model and print feature importance
        #feature_importances by data_2019to2022 train data

        feature_train, label_train = SMOTE(random_state=0).fit_resample(df_train_year_feature.to_numpy(), df_train_year_label.to_numpy())
        print("USE SMOTE Fit Imbalanced Data")
        #SMOTE : 生成訓練數據集的少數標籤資料，解決數據不平衡建模的採樣方法

        scaler = MinMaxScaler(feature_range=(-1, 1)) #limit normalize -1 to 1
        scaler.fit(feature_train) #用feature_train去塑形fit
        feature_train = scaler.transform(feature_train) #fit feature_train去正規化 feature_train
        xgboostModel = XGBClassifier(
            n_estimators = 200,
            max_depth = 7,
            learning_rate = 0.15,
            colsample_bytree = 1.0,
            min_child_weight  = 1,
            ) #用你找的參數 from 1.py result
        xgboostModel.fit(feature_train, label_train)

        # print(list(df_train_year_feature))
        # print(xgboostModel.feature_importances_)

        X = list(df_train_year_feature)
        Y = xgboostModel.feature_importances_
        Z = [x for _,x in sorted(zip(Y,X))]
        # print(Z)

        plt.barh(Z, xgboostModel.feature_importances_[xgboostModel.feature_importances_.argsort()]) #.argsort()
        plt.title("Multi Classify 0/1/2/3/4")
        plt.xlabel("Xgboost Feature Importance")
        plt.xlim([0, 0.3])
        plt.xticks()
        plt.savefig("Multi_Classify01234_Feature_Importance(by_train_data)", bbox_inches='tight',dpi=300)
        plt.clf()
        ''''''

    if True: #用回原始資料 Model預測train data 才對
        feature_train, label_train = df_train_year_feature.to_numpy(), df_train_year_label.to_numpy()
        feature_train = scaler.transform(feature_train)

        label_train_pred = xgboostModel.predict(feature_train)
        print("Train Acc:", sklearn.metrics.accuracy_score(label_train, label_train_pred))
        print("Train Macro F1 Score:", sklearn.metrics.f1_score(label_train, label_train_pred, average='macro'))
        print("Train weighted F1 Score:", sklearn.metrics.f1_score(label_train, label_train_pred, average='weighted'))

    if True: #use model to test data => acc/macro_f1

        test_year = str("2023") # data_2022 for test don't use it
        df_test_year = pd.read_feather(read_folder_path + test_year +"_2nd_preprocessing_data.feather")
        
        #loading test data 不打亂
        df_test_year_feature = df_test_year[[\
                                    "zone","stand","sprint_speed",\
                                    "spray_angle","launch_speed","launch_angle"]]
        df_test_year_label = df_test_year["events"]

        feature_test, label_test = df_test_year_feature.to_numpy(), df_test_year_label.to_numpy()
        feature_test = scaler.transform(feature_test) #記得用train來正規化test feature

        label_test_pred = xgboostModel.predict(feature_test)
        print("Test Acc:", sklearn.metrics.accuracy_score(label_test, label_test_pred))
        print("Test Macro F1 Score:", sklearn.metrics.f1_score(label_test, label_test_pred, average='macro'))
        print("Test weighted F1 Score:", sklearn.metrics.f1_score(label_test, label_test_pred, average='weighted'))

        """"""
    
    if True: #use model to test data => confuse matrix
        cm_array = sklearn.metrics.confusion_matrix(label_test, label_test_pred)
        print(cm_array)
        sklearn.metrics.plot_confusion_matrix(xgboostModel, feature_test, label_test, cmap='viridis')
        plt.savefig("Multi_Classify01234_Confusion_Matrix_Count(by_test_data)", bbox_inches='tight',dpi=300)
        plt.clf()


        """"""
        cm_array_percentage = cm_array/cm_array.sum(axis=0)
        print(cm_array_percentage)
        df_cm = pd.DataFrame(cm_array_percentage, index = [i for i in "01234"], columns = [i for i in "01234"])
        
        sn.heatmap(df_cm, annot=True, cmap='viridis')
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.yticks(rotation='horizontal')
        plt.savefig("Multi_Classify01234_Confusion_Matrix_Percentage(by_test_data)", bbox_inches='tight',dpi=300)
        plt.clf()

