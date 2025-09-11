#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
from pandas import MultiIndex, Int16Dtype
import xgboost as xgb
from matplotlib import pyplot as plt
import numpy as np
from sklearn.model_selection import cross_val_score
from tqdm import trange, tqdm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, Normalizer
from sklearn.linear_model import Lasso,ElasticNet,RidgeClassifier
from datetime import datetime
from sklearn.metrics import roc_auc_score, RocCurveDisplay, confusion_matrix
from sklearn.metrics import roc_curve, auc,recall_score,precision_score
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



# In[41]:


import time
import warnings

# In[42]:




# In[23]:


import sys
sys.path.append('./src')
import importlib

# In[24]:


import pickle 
output_dir = 'output'

with open(output_dir+'/raw_imputed.pkl', 'rb') as f:
    df_dict = pickle.load(f)
df_rna = pd.read_csv(output_dir+'/rna.csv')
df_rna.set_index('Unnamed: 0', inplace=True)
df_rna.index.rename('RID', inplace=True)







# In[2]:


import my_adni
importlib.reload(my_adni)
from my_adni import adni_common


# In[3]:


# In[25]:
#logger.info(df_dict['delta_ratio_bl']['event'].value_counts())




# In[ ]:




# In[33]:


my_adni.logger.info(f'rna rows: {len(df_rna)}')
my_adni.logger.info(f'rna cols: {len(df_rna.columns)}')


# In[4]:


# In[40]:


n_jobs = 1
xgb = XGBClassifier(tree_method="gpu_hist", nthread =1,enable_categorical=True )
lgb = LGBMClassifier()
rf = RandomForestClassifier(n_jobs=n_jobs )
svm = SVC()
lreg = LogisticRegression(n_jobs=n_jobs )
ridge = RidgeClassifier( )
lasso = LogisticRegression(n_jobs=n_jobs ,
    penalty='l1',
    solver='saga')
# XGB
param_learning_rate = [0.01,0.1,1.0]
param_iter = [100]
alpha_set = [0.0001, 0.01, 1]

param_n_estimators =  [100, 500]
param_depth = [5,10]


param_ridge = {"alpha": alpha_set,
               "max_iter": param_iter
              }   
param_lasso = {"C": alpha_set,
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
    {'probability':[False],'C': param_svm_c, 
               'kernel': ['linear']}
    ,    
              {'probability':[True],'C': param_svm_c, 
               'gamma': param_svm_c, 
               'kernel': ['rbf']}
     ,
    
              {'probability':[False],'C': param_svm_c, 
               'degree':[2],
               'gamma': param_svm_c, 
               'kernel': ['poly']}
]

# Logistic
param_lreg = { 'C' : [1.0, 5, 10],
              'max_iter': param_iter
              }

scoring = ['accuracy','f1','precision','recall']




# In[5]:


class ExpWrapper():
    def __init__(self):
        self.best_score = -1
        self.best_config = None
        self.best_pipeline = None
        self.best_event_value_method = None
        self.target_class_type = None
        self.best_class_counts = []
        self.class_counts = []
    def set_config(self, _gscv, config, event_value_method):
        self.gscv = _gscv
        self.config = config
        self.event_value_method = event_value_method
    
    def set_data(self,_target_class_type,  _data_x, _data_y):
        self.target_class_type = _target_class_type
        self.data_x = _data_x
        self.data_y = _data_y
        self.class_counts.append(self.data_y.value_counts()[0])
        self.class_counts.append(self.data_y.value_counts()[1])
        
        
    def set_exp(self,_exp):
        
        if self.best_score < round(_exp.gscv.best_score_,2):
            self.best_config = _exp.config   
            self.best_event_value_method = _exp.event_value_method
            self.best_score = round(_exp.gscv.best_score_,2)
            self.best_pipeline = _exp.gscv.estimator.steps
            self.best_class_counts = _exp.class_counts
            
                
    def get_best_exp_log(self):
        if self.best_pipeline is None:
            return 'Not yet'
        return f"{self.best_score},{self.best_pipeline[0][0]},{self.best_pipeline[1][0]},{self.best_config['cols_comb']},{_exp.best_event_value_method},{self.best_class_counts},({self.best_config['rna_filter']},{self.best_config['class_type']},{self.best_config['rna_filter_pvalue']})"

    def get_cur_exp_log(self):
        return f"{round(_exp.gscv.best_score_,2)},{_exp.gscv.estimator.steps[0][0]},{_exp.gscv.estimator.steps[1][0]},{_exp.config['cols_comb']},{_exp.event_value_method},{self.class_counts},({self.config['rna_filter']},{self.config['class_type']},{self.config['rna_filter_pvalue']})"
        
    def run(self):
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
    _gscv_result_df['target_class_type'] = exp.target_class_type
    _gscv_result_df['event_value_method'] = exp.event_value_method
    _gscv_result_df['cols_demo'] = exp.config['cols_comb'][0]
    _gscv_result_df['cols_neuro'] = exp.config['cols_comb'][1]
    _gscv_result_df['cols_protein'] = exp.config['cols_comb'][2]
    _gscv_result_df['cols_fdg'] = exp.config['cols_comb'][3]    
    _gscv_result_df['cols_rna'] = exp.config['cols_comb'][4]    
    _gscv_result_df['# of cols'] = len(exp.config['general_features'])+len(exp.config['rna_features'])
    _gscv_result_df['class_type'] = exp.config['class_type']
    _gscv_result_df['rna_filter'] = exp.config['rna_filter']
    _gscv_result_df['rna_filter_pvalue'] = exp.config['rna_filter_pvalue']
    _gscv_result_df['scaling'] = exp.gscv.estimator.steps[0][0]
    _gscv_result_df['elapsed_time'] = elapsed_time
    _gscv_result_df['time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _cols_param = [c for c in _gscv_result_df.columns if c.startswith("param_")]
    _gscv_result_df.drop(_cols_param, axis=1, inplace=True)
    return _gscv_result_df, exp, elapsed_time



# In[15]:


# In[34]:


col_type_map = {}
col_type_map[0] = my_adni.cols_demo
col_type_map[1] = my_adni.cols_nero
col_type_map[2] = my_adni.cols_protein
col_type_map[3] = ['Neural injury']
col_type_map[4] = []


feature_comb = []


for class_type in my_adni.rnd_filter_groups:
    for m in ['deseq2']:
        for p in [0.01,0.05]:            
            filename=  output_dir+"/probes/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
            my_adni.logger.info(filename)
            with open(filename) as f:
                col_type_map[len(col_type_map)-1]  = f.read().splitlines()       
                for cols_comb in list(itertools.product([0, 1], repeat=len(col_type_map))):
                    if cols_comb == (0,)*len(col_type_map):
                        continue
                    _cols = []
                    for _i in range(len(cols_comb)-1):                    
                        if cols_comb[_i]:
                            _cols.extend(col_type_map[_i])
                    if cols_comb[len(col_type_map)-1]:
                        feature_comb.append((class_type,cols_comb, m, p, _cols, col_type_map[len(col_type_map)-1]))
                    else:
                        feature_comb.append((class_type,cols_comb, m, p, _cols, []))
                   
'''
base_dir = output_dir+'/gsea/20240227'

file_list = os.listdir(base_dir)

for _f in file_list:
    if not _f.startswith("probes_"):
        continue
    _f_df = pd.read_csv(base_dir+"/"+_f,sep='\t')
    name = _f.replace('.tsv',"").replace('probes_',"")
    #print(_f)
    #feature_comb.append((name,(0, 0, 0, 0, 1), 'gsea', 0.05, [],list( _f_df['Probe Set ID'].unique() )))


for _f in file_list:
    if not _f.startswith("common_probes_cumci_ad_deseq2_0_05_") or 'BP_GOBP'  in _f:
        continue
    with open(base_dir+"/"+_f) as f:
        rnas = f.read().splitlines()
    name = _f.replace('.txt',"").replace('common_probes_cumci_ad_deseq2_0_05_',"")
    #print(_f)
    #feature_comb.append((name,(0, 0, 0, 0, 1), 'mmse', 0.05, [],rnas))
'''                                                
_row_list = []
for class_type, cols_comb,  rna_filter, pvalue, features, rna_features in feature_comb:
    #if cols_comb[1] == 1:
    #    continue
    _row = {}
    _row['class_type'] = class_type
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


# In[8]:
'''

_rna_mci_ad = list(feature_comb_df[ (feature_comb_df['class_type']=='cumci_ad') & (feature_comb_df['cols_comb']==(0, 0, 0, 0, 1)) & (feature_comb_df['rna_filter_pvalue']==0.05)	 ]['rna_features'].values[0])

base_dir = output_dir+'/gsea/20240227'

file_list = os.listdir(base_dir)

for _f in file_list:
    if not _f.startswith("probes_"):
        continue
    name = _f.replace('.tsv',"").replace('probes_',"")
    
    #_rna = list(feature_comb_df[ (feature_comb_df['class_type']==name) & (feature_comb_df['cols_comb']==(0, 0, 0, 0, 1)) & (feature_comb_df['rna_filter_pvalue']==0.05)]['rna_features'].values[0])
    
    #print(len(set(_rna).intersection(set(_rna_mci_ad))))

'''
# In[9]:


_row_list = []


for class_type in my_adni.rnd_filter_groups:
    for m in ['deseq2']:
        for p in [0.01,0.05]:            
            filename=  output_dir+"/probes/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
            my_adni.logger.info(filename)
            num_of_rna = 0
            with open(filename) as f:
                num_of_rna = len( f.read().splitlines()       )

            _row = {}
            _row['class_type'] = class_type
            #_row['rna_filter'] = m
            _row['rna_filter_pvalue'] = p
            _row['# of features'] = num_of_rna
            _row_list.append(_row)
'''
base_dir = output_dir+'/gsea/20240227'

file_list = os.listdir(base_dir)

for _f in file_list:
    if not _f.startswith("probes_"):
        continue
    _f_df = pd.read_csv(base_dir+"/"+_f,sep='\t')
    name = _f.replace('.tsv',"").replace('probes_',"")
    
    _row = {}
    _row['class_type'] = name
    _row['rna_filter_pvalue'] = 0.05
    _row['# of features'] = len(list( _f_df['Probe Set ID'].unique() ))
    #_row_list.append(_row)

file_list = os.listdir(base_dir)

for _f in file_list:
    if not _f.startswith("common_probes_cumci_ad_deseq2_0_05_") or 'BP_GOBP'  in _f:
        continue

    with open(base_dir+"/"+_f) as f:
        rnas = f.read().splitlines()
    
    
    name = _f.replace('.txt',"").replace('common_probes_cumci_ad_deseq2_0_05_',"")
    
    _row = {}
    _row['class_type'] = name
    _row['rna_filter_pvalue'] = 0.05
    _row['# of features'] = len(rnas)
    #_row_list.append(_row)
'''
rna_feature_df = pd.DataFrame(_row_list)
rna_feature_df


# In[10]:


rna_feature_df.to_csv(my_adni.output_dir+'/probe_stat.csv', index=None)


# In[11]:


feature_comb_df[feature_comb_df['rna_filter']=='mmse']


# # 종속변수: event

# In[16]:


#event_value_methods = ['delta_bl_ratio','delta_event_ratio','delta_avg_ratio','bl','event','avg','delta_bl','delta_event','delta_avg']
#event_value_methods = ['delta_bl_ratio','delta_event_ratio','bl','event','delta_bl','delta_event']


#_model_list = [('svm',svm,param_svm,'m'),('ridge',ridge,param_ridge,'b'),('rf',rf,param_rf,'g'),('lasso',lasso,param_lasso,'r'),('xgb',xgb,param_xgb,'y')]
_model_list = [('svm',svm,param_svm,'m'),('ridge',ridge,param_ridge,'b'),('rf',rf,param_rf,'g'),('lasso',lasso,param_lasso,'r')]
#_model_list = [('svm',svm,param_svm,'m')]

_scaler_list = [('None',None),('StandardScaler', StandardScaler()), ('MinMaxScaler', MinMaxScaler()), ('MaxAbsScaler', MaxAbsScaler()), ('RobustScaler', RobustScaler()), ('Normalizer', Normalizer())]
_scaler_list = [('None',None)]

target_class_types = ['cu_mci','mci_ad']


_event_value_methods = my_adni.value_reduce_methods


_total = len(_scaler_list)*len(_model_list)*len(my_adni.value_reduce_methods)*len(feature_comb_df)
my_adni.logger.info(f'the number of experiments : {_total}')

_feature_comb_list = []

my_adni.logger.info(f'building data : {len(my_adni.value_reduce_methods)*len(feature_comb_df)}')

for event_value_method in _event_value_methods:
    for target_class_type in target_class_types:
        #print(target_class_type,df_sub['event'].value_counts())
        for fi,frow, in feature_comb_df.iterrows():
            class_type = frow['class_type']
            cols_comb = frow['cols_comb']
            #if not cols_comb == (0, 0, 0, 0, 1):
            #    continue
            features = frow['general_features']
            rna_features = frow['rna_features']
            #print(features)
            #if 'Neural injury' in features:
            #    features.remove('Neural injury')
    
            df_sub = df_dict[event_value_method][['time','event'] + features].merge(df_rna[rna_features], left_index = True, right_index = True)
            
            df_sub = my_adni.adni_common.data_filtering_by_classtype(target_class_type,df_sub)   
            df_sub['event'] = df_sub['event'].astype('category')                             
            _data_x = df_sub[ [a for a in df_sub.columns if a not in ['event','time']] ]
            _data_y = df_sub['event']
            
    
    
            _feature_comb_list.append({'row':frow,'target_class_type':target_class_type,'event_value_method':event_value_method, '_data_x':_data_x, '_data_y':_data_y})


# In[43]:


exp_config_list = []
logging.info(f'building model : {len(_scaler_list)*len(_model_list)}')

#for cols_comb, conversion_type, rna_filter, pvalue, features,rna_features in feature_comb:
for scaler in _scaler_list:        
    #for event_value_method in _event_value_methods:
    for model_name,m, p, _c in _model_list:
        _params = None
        if type(p) == list:
            _params = []
            for param_items in p:
                _params.append({ model_name+"__"+k: v for k, v in param_items.items() })
        else:
            _params = { model_name+"__"+k: v for k, v in p.items() }
        
        pipe = Pipeline([scaler, (model_name,m)])
        
        _gscv = GridSearchCV (pipe, param_grid = _params, scoring ='f1', cv = 5, refit=True, n_jobs=1, verbose=0)

        for _data in _feature_comb_list:

            exp = ExpWrapper()
            exp.set_config(_gscv, _data['row'], _data['event_value_method'])
            exp.set_data( _data['target_class_type'],_data['_data_x'], _data['_data_y'])
            
            exp_config_list.append(exp)
                

my_adni.logger.info(str(len(exp_config_list)))



# In[17]:


# In[45]:



_exp_config_list = random.sample(exp_config_list , k=1000)
_exp_config_list = exp_config_list



#output_filename = output_dir+"/cv_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".csv"
output_filename = output_dir+"/cv_test.csv"

my_adni.logger.info(output_filename)


if os.path.isfile(output_filename):
    os.remove(output_filename)




mng = multiprocessing.Manager()
lock = mng.Lock()
processed = 0

best_exp = {}
for target_class_type in target_class_types:
    best_exp[target_class_type] = ExpWrapper()


with ProcessPoolExecutor() as executor:

    _futures = [executor.submit(_gridcv, _exp_config) for _exp_config in _exp_config_list]

    for f in as_completed(_futures):
        
        _gscv_result_df, _exp, elapsed_time = f.result()
        with lock:
            processed += 1
            _gscv_result_df['elapsed_time'] = elapsed_time
            _p = round( ((processed/len(_exp_config_list)))*100, 0)
            if not os.path.exists(output_filename):
                _gscv_result_df.to_csv(output_filename, sep='\t', index=False, mode='w', encoding='utf-8-sig')
            else:
                _gscv_result_df.to_csv(output_filename, sep='\t', index=False, mode='a', encoding='utf-8-sig', header=False)

            best_exp[_exp.target_class_type].set_exp(_exp)
            my_adni.logger.info(f'{_p}% {processed} processed / {len(_exp_config_list)-processed} remain /  {round(elapsed_time,0)}ms')    
            my_adni.logger.info("CUR:"+_exp.get_cur_exp_log())
            for target_class_type in target_class_types:
                my_adni.logger.info(target_class_type+":"+best_exp[target_class_type].get_best_exp_log())
            my_adni.logger.info("")
        





my_adni.logger.info("DONE!")


# In[46]:


# In[ ]:


pd.read_csv(output_filename, delimiter='\t')


# In[ ]:




