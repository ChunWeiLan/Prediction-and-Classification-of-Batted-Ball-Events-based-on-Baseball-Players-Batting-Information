import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.utils import shuffle
import sklearn.linear_model 
from sklearn.model_selection import cross_validate
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
import optuna
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score


if __name__ == '__main__':

    if True: #loading train data
        read_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\2nd_preprocessing_data\\")
        save_folder_path = str("C:\\Users\\USER\\Desktop\\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\\XGBoost\\")

        train_year = str("data_2019to2022") # data_2023 for test don't use it
        df_train_year = pd.read_feather(read_folder_path + train_year +"_2nd_preprocessing_data.feather")
        print(df_train_year)
        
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


    def Kold_XGBClassifier_SMOTE(feature, label, parameter): #default parameter
        from sklearn.metrics import accuracy_score, f1_score

        feature = feature.to_numpy()
        label = label.to_numpy()

        ACC_train_KFold_list = []
        ACC_vaild_KFold_list = []
        F1_Macro_train_KFold_list = []
        F1_Macro_vaild_KFold_list = []


        def custom_split(df, years): #根据年份进行时间序列交叉验证，其中训练集是累积的，并且验证集总是在训练集之后的一个年份。您可以通过修改 custom_split 函数来实现这个目标
            for i in range(len(years)-1):
                train_index = df[df['game_year'] <= years[i]].index
                valid_index = df[df['game_year'] == years[i+1]].index
                yield train_index, valid_index
        
        years_to_validate = [2019, 2020, 2021, 2022]
        for train_index, valid_index in custom_split(df_train_year, years_to_validate):
            # print("Train index:", train_index)
            # print("Valid index:", valid_index)

            # print("Vaild index:", valid_index)
            feature_train, feature_vaild =\
                feature[train_index], feature[valid_index]

            label_train, label_vaild =\
                label[train_index], label[valid_index]

            feature_train, label_train = SMOTE(random_state=0).fit_resample(feature_train, label_train)
            print("USE SMOTE Fit Imbalanced Data")
            #SMOTE : 生成訓練數據集的少數標籤資料，解決數據不平衡建模的採樣方法

            scaler = MinMaxScaler(feature_range=(-1, 1)) #limit normalize -1 to 1
            scaler.fit(feature_train) #用feature_train去塑形fit

            feature_train = scaler.transform(feature_train) #fit feature_train去正規化 feature_train
            feature_vaild = scaler.transform(feature_vaild) #fit feature_train去正規化 feature_vaild

            xgboostModel = XGBClassifier(**parameter)
            xgboostModel.fit(feature_train, label_train)

            label_train_pred = xgboostModel.predict(feature_train)
            ACC_train_KFold_list.append(accuracy_score(label_train, label_train_pred))
            F1_Macro_train_KFold_list.append(f1_score(label_train, label_train_pred, average='macro'))

            label_vaild_pred = xgboostModel.predict(feature_vaild)
            ACC_vaild_KFold_list.append(accuracy_score(label_vaild, label_vaild_pred))
            F1_Macro_vaild_KFold_list.append(f1_score(label_vaild, label_vaild_pred, average='macro'))

        weight_valid_list = [0.25, 0.25, 0.5] #時間序列驗證 Time series forecasting using a weighted cross-validation evolutionary artificial neural network ensemble
        print("ACC_train_KFold_list = ",ACC_train_KFold_list)
        print("train_weight_accuracy = ", np.sum(np.array(ACC_train_KFold_list)*np.array(weight_valid_list)))
        print()        
        print("ACC_vaild_KFold_list = ",ACC_vaild_KFold_list)
        print("vaild_weight_accuracy = ",np.sum(np.array(ACC_vaild_KFold_list)*np.array(weight_valid_list)))
        print()
        print("F1_Macro_train_KFold_list = ",F1_Macro_train_KFold_list)
        print("train_weight_F1_Macro = ",np.sum(np.array(F1_Macro_train_KFold_list)*np.array(weight_valid_list)))
        print()
        print("F1_Macro_vaild_KFold_list = ",F1_Macro_vaild_KFold_list)
        print("vaild_weight_F1_Macro = ",np.sum(np.array(F1_Macro_vaild_KFold_list)*np.array(weight_valid_list)))
        print("-"*25)
        print('v'*50)
        return np.sum(np.array(F1_Macro_vaild_KFold_list)*np.array(weight_valid_list))

        # 我感觉更常用的是Macro-F1。统计各个类别的TP、FP、FN、TN，分别计算各自的Precision和Recall，得到各自的F1值，然后取平均值得到Macro-F1
        # https://zhuanlan.zhihu.com/p/147663370该方法最简单，直接将不同类别的评估指标（Precision/ Recall/ F1-score）加起来求平均，给所有类别相同的权重。该方法能够平等看待每个类别，但是它的值会受稀有类别影响。




    def objective(trial):#find best parameter by train data
        """
        A function to train a model using different hyperparamerters combinations provided by Optuna.
        """

        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300, step = 50),
            'max_depth': trial.suggest_int('max_depth', 1, 10, step = 1),
            'learning_rate': trial.suggest_float("learning_rate", 0.05, 0.3, step = 0.05),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0, step = 0.2),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 5, step = 1)
        }
            # n_estimators: 樹的數量
            # max_depth: 每顆樹的最大深度
            # learning_rate: 範圍通常在0.01-0.2之間
            # colsample_bytree：每次建樹可以使用多少比例的features
        print('^'*50)
        return Kold_XGBClassifier_SMOTE(feature = df_train_year_feature, label = df_train_year_label, parameter = params)

    # Creating Optuna object and defining its parameters
    study = optuna.create_study(sampler= optuna.samplers.TPESampler(),direction='maximize')
    study.optimize(objective, n_trials = 500)

    # Showing optimization results
    print('Number of finished trials:', len(study.trials))
    print('Best trial parameters:', study.best_trial.params)
    print('Best score:', study.best_value)


'''
[I 2023-10-30 19:35:49,778] Trial 50 finished with value: 0.5896168115633702 and parameters: {'n_estimators': 200, 'max_depth': 7, 'learning_rate': 0.15000000000000002, 'colsample_bytree': 1.0, 'min_child_weight': 1}. Best is trial 50 with value: 0.5896168115633702.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
USE SMOTE Fit Imbalanced Data
USE SMOTE Fit Imbalanced Data
USE SMOTE Fit Imbalanced Data
ACC_train_KFold_list =  [0.8829062440884154, 0.8674365282939852, 0.8455371471726612]
train_weight_accuracy =  0.8603542666819307

ACC_vaild_KFold_list =  [0.7763803534848268, 0.7785701272675221, 0.7872258172955711]
vaild_weight_accuracy =  0.7823505288358727

F1_Macro_train_KFold_list =  [0.8818250247254966, 0.8661405061420397, 0.8440485064476689]
train_weight_F1_Macro =  0.8590156359407186

F1_Macro_vaild_KFold_list =  [0.5849307361154825, 0.5898732423829143, 0.5918316338775419]
vaild_weight_F1_Macro =  0.5896168115633702
'''

# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
# import numpy as np 
# from sklearn.model_selection import KFold
# X = np.array([[1, 2], [3, 4], [1, 2], [3, 4]])
# y = np.array([1, 2, 3, 4])
# kf = KFold(n_splits=4, random_state=None, shuffle=False)
# KFold(n_splits=4, random_state=None, shuffle=False)
# for train_index, test_index in kf.split(X):
#     print("TRAIN index:", train_index, "TEST index:", test_index)
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#     print(X_test, y_test)
#     print()
