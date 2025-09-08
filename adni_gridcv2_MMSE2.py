#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd 
import numpy as np
from matplotlib import pyplot as plt
from pandas import MultiIndex, Int16Dtype
from tqdm import trange, tqdm
from datetime import datetime

from scipy.special import softmax,expit
import itertools    
import os
import logging
from tqdm import tqdm
from sklearn.exceptions import ConvergenceWarning
import multiprocessing
from concurrent.futures import wait
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from sklearn.exceptions import ConvergenceWarning
import random
import logging
from tqdm import tqdm
import gc
import time
import warnings


import sys
sys.path.append('./src')
import importlib


import pickle 
output_dir = '/disk2/output/mci'

with open(output_dir+'/raw.pkl', 'rb') as f:
    df_dict = pickle.load(f)
df_rna = pd.read_csv(output_dir+'/rna.csv')
df_rna.set_index('Unnamed: 0', inplace=True)
df_rna.index.rename('RID', inplace=True)


# In[ ]:


import my_adni
importlib.reload(my_adni)
from my_adni import adni_common
from my_adni import logger


# In[ ]:


import xgboost as xgb
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier
from sklearn.svm import SVC, SVR
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, Normalizer
from sklearn.linear_model import Lasso,ElasticNet,RidgeClassifier
from sklearn.metrics import roc_auc_score, RocCurveDisplay, confusion_matrix
from sklearn.metrics import roc_curve, auc,recall_score,precision_score
from sklearn import linear_model

n_jobs = 1
xgb = XGBRegressor(tree_method="gpu_hist", nthread =1,enable_categorical=True )
lgb = LGBMClassifier()
rf = RandomForestRegressor(n_jobs=n_jobs )
svm = SVR()
#lreg = LogisticRegression( )
ridge = linear_model.Ridge()
lasso = linear_model.Lasso()


# In[ ]:


# XGB
param_learning_rate = [0.01,0.1,1.0]
#param_iter = [1000,10000,100000]
param_iter = [100,1000]
alpha_set = [0.0001, 0.01, 1]

#param_n_estimators =  [100, 500]
param_n_estimators =  [100, 200]
param_depth = [5,10]


param_lasso = param_ridge = {"alpha": alpha_set,
               "max_iter": param_iter
              }   
param_rf= {"max_depth": param_depth             ,
              "n_estimators": param_n_estimators
              }    
param_xgb = {"max_depth": param_depth,
             "min_child_weight" : [1,5,10]
             ,
              "n_estimators": param_n_estimators
              }    
# LGB                        
param_lgb = {"learning_rate" : param_learning_rate,
             "max_depth" : param_depth,
             "num_leaves" : [100,500,1000],
             "n_estimators" : param_n_estimators
              }


# SVM
param_svm_c = [0.001, 0.01, 1.0]

param_svm = [
    {'C': param_svm_c, 
               'kernel': ['linear']}
    ,    
              {'C': param_svm_c, 
               'gamma': param_svm_c, 
               'kernel': ['rbf']}
     ,
    
              {'C': param_svm_c, 
               'degree':[2],
               'gamma': param_svm_c, 
               'kernel': ['poly']}
]

# Logistic
param_lreg = { 'C' : [1.0, 5, 10],
              'max_iter': param_iter
              }

scoring = ['accuracy','f1','precision','recall']




# In[49]:


class ExpWrapper():
    def __init__(self):
        self.best_score = -1
        self.best_config = None
        self.best_pipeline = None
        self.best_event_value_method = None
        self.best_data_x_type = None
        self.data_x_type  = None
        self.dependent_variable = None
        self.best_class_counts = []
        self.class_counts = []
    def set_config(self, _gscv, config, event_value_method):
        self.gscv = _gscv
        self.config = config
        self.event_value_method = event_value_method
    
    def set_data(self,_data_x_type,_dependent_variable,  _data_x, _data_y):
        self.data_x_type = _data_x_type
        self.dependent_variable = _dependent_variable
        self.data_x = _data_x
        self.data_y = _data_y
        #self.class_counts.append(self.data_y.value_counts()[0])
        #self.class_counts.append(self.data_y.value_counts()[1])
        
        
    def set_exp(self,_exp):
        
        if self.best_score < round(_exp.gscv.best_score_,2):
            self.best_config = _exp.config   
            self.best_data_x_type = _exp.data_x_type   
            self.best_event_value_method = _exp.event_value_method
            self.best_score = round(_exp.gscv.best_score_,2)
            self.best_pipeline = _exp.gscv.estimator.steps
            self.best_class_counts = ""
            
                
    def get_best_exp_log(self):
        if self.best_pipeline is None:
            return 'Not yet'
        return f"{self.best_score},{self.best_pipeline[0][0]},{self.best_pipeline[1][0]},{self.best_config['cols_comb']},{self.best_event_value_method},{self.best_data_x_type},{self.best_class_counts},({self.best_config['rna_filter']},{self.best_config['rna_filter_class_type']},{self.best_config['rna_filter_pvalue']})"

    def get_cur_exp_log(self):
        return f"{round(self.gscv.best_score_,2)},{self.gscv.estimator.steps[0][0]},{self.gscv.estimator.steps[1][0]},{self.config['cols_comb']},{self.event_value_method},{self.dependent_variable},{self.data_x_type},{self.class_counts},({self.config['rna_filter']},{self.config['rna_filter_class_type']},{self.config['rna_filter_pvalue']})"
        
    def run(self):
        logger.info(self.gscv)
#        with warnings.catch_warnings():
#            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        self.gscv.fit(self.data_x, self.data_y)
        


ConvergenceWarning('ignore')
#with warnings.catch_warnings():
#    warnings.filterwarnings("ignore", category=ConvergenceWarning)
def _gridcv(exp):
    start_time = time.process_time()
    exp.run()
    elapsed_time = time.process_time() - start_time
    _gscv_result_df = pd.DataFrame.from_dict(data=exp.gscv.cv_results_, orient='columns')
    _gscv_result_df = _gscv_result_df[_gscv_result_df['rank_test_score'] == 1].head(1)
    _gscv_result_df['model'] = exp.gscv.estimator.steps[1][0]
    _gscv_result_df['data_x_type'] = exp.data_x_type
    _gscv_result_df['dependent_variable'] = exp.dependent_variable
    _gscv_result_df['event_value_method'] = exp.event_value_method
    _gscv_result_df['cols_demo'] = exp.config['cols_comb'][0]
    _gscv_result_df['cols_neuro'] = exp.config['cols_comb'][1]
    _gscv_result_df['cols_protein'] = exp.config['cols_comb'][2]
    _gscv_result_df['cols_fdg'] = exp.config['cols_comb'][3]    
    _gscv_result_df['cols_rna'] = exp.config['cols_comb'][4]    
    _gscv_result_df['# of cols'] = len(exp.config['general_features'])+len(exp.config['rna_features'])
    _gscv_result_df['rna_filter_class_type'] = exp.config['rna_filter_class_type']
    _gscv_result_df['rna_filter'] = exp.config['rna_filter']
    _gscv_result_df['rna_filter_pvalue'] = exp.config['rna_filter_pvalue']
    _gscv_result_df['scaling'] = exp.gscv.estimator.steps[0][0]
    _gscv_result_df['elapsed_time'] = elapsed_time
    _gscv_result_df['time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _cols_param = [c for c in _gscv_result_df.columns if c.startswith("param_")]
    _gscv_result_df.drop(_cols_param, axis=1, inplace=True)
    #logger.info(exp.gscv)
    return _gscv_result_df, exp, elapsed_time



# In[45]:


# In[34]:


col_type_map = {}
col_type_map[0] = my_adni.cols_demo
col_type_map[1] = my_adni.cols_nero
col_type_map[2] = my_adni.cols_protein
col_type_map[3] = ['Neural injury']
col_type_map[4] = []

data_x_type_list = ["0","1","1_2","all"]
feature_comb = []


for class_type in my_adni.class_types:
    for m in ['deseq2']:
        for p in [0.01]:            
            filename=  output_dir+"/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
            logger.info(filename)
            with open(filename) as f:
                col_type_map[len(col_type_map)-1]  = f.read().splitlines()       
                for data_x_type in data_x_type_list:
                    for dependent_variable in my_adni.cols_nero:
                        for cols_comb in list(itertools.product([0, 1], repeat=len(col_type_map))):
                            if cols_comb == (0,)*len(col_type_map):
                                continue
                            _cols = []
                            for _i in range(len(cols_comb)-1):                    
                                if cols_comb[_i]:
                                    _cols.extend(col_type_map[_i])
                            if cols_comb[len(col_type_map)-1]:
                                feature_comb.append((data_x_type, dependent_variable, class_type,cols_comb, m, p, _cols, col_type_map[len(col_type_map)-1]))
                            else:
                                feature_comb.append(( data_x_type, dependent_variable, class_type,cols_comb, m, p, _cols, []))
                        
    
_row_list = []
for data_x_type, dependent_variable, class_type, cols_comb,  rna_filter, pvalue, features, rna_features in feature_comb:
    if cols_comb[0] == 1 or cols_comb[1] == 1 or cols_comb[3] == 1 or cols_comb[2] == 1:
        continue
    _row = {}
    _row['data_x_type'] = data_x_type
    _row['dependent_variable'] = dependent_variable
    
    _row['rna_filter_class_type'] = class_type
    _row['cols_comb'] = cols_comb
    _row['rna_filter'] = rna_filter
    _row['rna_filter_pvalue'] = pvalue
    _row['# of features'] = len(features+rna_features)
    _row['general_features'] = (features)
    _row['rna_features'] = (rna_features)
    _row_list.append(_row)
feature_comb_df = pd.DataFrame(_row_list)
feature_comb_df
#feature_comb_df = feature_comb_df[feature_comb_df['rna_filter'] == 'deseq2']


# In[42]:


_row_list = []


for class_type in my_adni.class_types:
    for m in ['deseq2']:
        for p in [0.01,0.05]:            
            filename=  output_dir+"/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
            logger.info(filename)
            num_of_rna = 0
            with open(filename) as f:
                num_of_rna = len( f.read().splitlines()       )

            _row = {}
            _row['rna_filter_class_type'] = class_type
            #_row['rna_filter'] = m
            _row['rna_filter_pvalue'] = p
            _row['# of features'] = num_of_rna
            _row_list.append(_row)
rna_feature_df = pd.DataFrame(_row_list)
rna_feature_df


# In[ ]:


rna_feature_df.to_csv(output_dir+'/deseq2.csv')


# In[ ]:


#event_value_methods = ['delta_bl_ratio','delta_event_ratio','delta_avg_ratio','bl','event','avg','delta_bl','delta_event','delta_avg']
#event_value_methods = ['delta_bl_ratio','delta_event_ratio','bl','event','delta_bl','delta_event']

#del _feature_comb_list
#del exp_config_list
gc.collect()

_model_list = [('svm',svm,param_svm,'m'),('ridge',ridge,param_ridge,'b'),('rf',rf,param_rf,'g'),('lasso',lasso,param_lasso,'r'),('xgb',xgb,param_xgb,'y')]
_model_list = [('svm',svm,param_svm,'m'),('ridge',ridge,param_ridge,'b'),('rf',rf,param_rf,'g')]

_scaler_list = [('None',None),('StandardScaler', StandardScaler()), ('MinMaxScaler', MinMaxScaler()), ('MaxAbsScaler', MaxAbsScaler()), ('RobustScaler', RobustScaler()), ('Normalizer', Normalizer())]
_scaler_list = [('None',None)]

target_class_types = ['cu_mci','mci_ad']


_event_value_methods = my_adni.value_reduce_methods


#_total = len(_scaler_list)*len(_model_list)*len(my_adni.value_reduce_methods)*len(feature_comb_df)
logger.info(f'the number of experiments :{len(my_adni.cols_nero)*len(_event_value_methods)*len(feature_comb_df)}')

_feature_comb_list = []

#logger.info(f'building data : {len(my_adni.cols_nero)*len(_event_value_methods)*len(feature_comb_df)}')

_count = 0
for event_value_method in _event_value_methods:
    
    df_sub__ = df_dict[event_value_method][['time','event'] + my_adni.cols_nero + features].merge(df_rna[rna_features], left_index = True, right_index = True)
    df_sub = df_sub__.copy(deep=True)     
    
    for fi,frow, in feature_comb_df[(feature_comb_df['rna_filter'] == 'deseq2')].iterrows():
        _count+=1
        #if _count > 100:
        #    break
        cols_comb = frow['cols_comb']
        features = frow['general_features']
        rna_features = frow['rna_features']
        data_x_type = frow['data_x_type']
        dependent_variable = frow['dependent_variable']
        #if 'Neural injury' in features:
        #    features.remove('Neural injury')      

        
        if data_x_type == 'all':
            df_sub2 = df_sub
        else:
            df_sub2 = df_sub[ (df_sub['event'] == data_x_type) ]
            
        _data_x = df_sub2[ [a for a in df_sub2.columns if a not in ['event','time']+my_adni.cols_nero] ]
        _data_y = df_sub2[dependent_variable]              

        _feature_comb_list.append({'event_value_method':event_value_method,'row':frow,'data_x_type':data_x_type,'dependent_variable':dependent_variable, '_data_x':_data_x, '_data_y':_data_y})

logging.info(f'feature_comb_list : {len(_feature_comb_list)}')



# In[43]:


exp_config_list = []


#for cols_comb, conversion_type, rna_filter, pvalue, features,rna_features in feature_comb:
for scaler in _scaler_list:        
#    for event_value_method in _event_value_methods:
    for model_name,m, p, _c in _model_list:
        _params = None
        if type(p) == list:
            _params = []
            for param_items in p:
                _params.append({ model_name+"__"+k: v for k, v in param_items.items() })
        else:
            _params = { model_name+"__"+k: v for k, v in p.items() }
        
        pipe = Pipeline([scaler, (model_name,m)])
        
        _gscv = GridSearchCV (pipe, param_grid = _params, scoring ='neg_mean_absolute_error', cv = 5, refit=False, n_jobs=1, verbose=0)

        for _data in _feature_comb_list:

            exp = ExpWrapper()
            exp.set_config(_gscv, _data['row'], _data['event_value_method'])
            exp.set_data( _data['data_x_type'],_data['dependent_variable'],_data['_data_x'], _data['_data_y'])
            
            exp_config_list.append(exp)
                

logger.info(str(len(exp_config_list)))


# In[ ]:


# In[45]:

_exp_config_list =  random.sample(exp_config_list, k=5)
#_exp_config_list =  exp_config_list
random.shuffle(_exp_config_list)

output_filename = output_dir+"/cv_MMSE_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".csv"
#output_filename = output_dir+"/cv_test2.csv"

logger.info(output_filename)


if os.path.isfile(output_filename):
    os.remove(output_filename)




mng = multiprocessing.Manager()
lock = mng.Lock()
processed = 0

best_exp = {}
for dependent_variable in my_adni.cols_nero:
    best_exp[dependent_variable] = ExpWrapper()


with ProcessPoolExecutor() as executor:

    _futures = [executor.submit(_gridcv, _exp_config) for _exp_config in _exp_config_list]

    for f in as_completed(_futures):
        
        _gscv_result_df, _exp, elapsed_time = f.result()
        logger.info(_gscv_result_df)
        with lock:
            processed += 1
            _gscv_result_df['elapsed_time'] = elapsed_time
            _p = round( ((processed/len(_exp_config_list)))*100, 0)
            if not os.path.exists(output_filename):
                _gscv_result_df.to_csv(output_filename, sep='\t', index=False, mode='w', encoding='utf-8-sig')
            else:
                _gscv_result_df.to_csv(output_filename, sep='\t', index=False, mode='a', encoding='utf-8-sig', header=False)
            logger.info("---")
            best_exp[_exp.dependent_variable].set_exp(_exp)
            logger.info("###")
            logger.info(f'{_p}% {processed} processed / {len(_exp_config_list)-processed} remain /  {round(elapsed_time,0)}ms')    
            logger.info("CUR:"+_exp.get_cur_exp_log())
            for dependent_variable in my_adni.cols_nero:
                logger.info(dependent_variable+":"+best_exp[dependent_variable].get_best_exp_log())
            logger.info("")
        





logger.info("DONE!")


# In[46]:


# In[ ]:





# In[ ]:





# In[ ]:




