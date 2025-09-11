import my_adni as my
import pandas as pd



def load_feature_comb():
    feature_comb = []

    for class_type in my.class_types:
        for m in ['deseq2']:
            for p in [0.01,0.05]:            
                filename=  my.output_dir+"/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
                my.logger.info(filename)
                with open(filename) as f:
                    col_type_map[len(my.col_type_map)-1]  = f.read().splitlines()       
                    for data_x_type in my.data_x_type_list:
                        for dependent_variable in my.cols_nero:
                            for cols_comb in list(itertools.product([0, 1], repeat=len(my.col_type_map))):
                                if cols_comb == (0,)*len(my.col_type_map):
                                    continue
                                _cols = []
                                for _i in range(len(my.cols_comb)-1):                    
                                    if cols_comb[_i]:
                                        _cols.extend(my.col_type_map[_i])
                                if cols_comb[len(my.col_type_map)-1]:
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
    #feature_comb_df = feature_comb_df[feature_comb_df['rna_filter'] == 'deseq2']
    return feature_comb_df



def load_rna_features():
    _row_list = []
    for class_type in my.rnd_filter_groups:
        for m in ['deseq2']:
            for p in [0.01,0.05]:            
                filename=  my.output_dir+"/probes_"+class_type+"_"+m+"_"+str(p)+".txt"
                my.logger.info(filename)
                with open(filename) as f:
                    rna_list = f.read().splitlines() 
    
                _row = {}
                _row['rna_filter_class_type'] = class_type
                _row['rna_filter_pvalue'] = p
                _row['# of features'] = len(rna_list)
                _row['rna_list'] = rna_list
                _row_list.append(_row)
    rna_feature_df = pd.DataFrame(_row_list)
    return rna_feature_df


def df_type_convert(_df):        
    _df['VISCODE2'] = _df['VISCODE2'].astype('int')
    _df['PTGENDER'] = _df['PTGENDER'].astype('category')
    _df['Neural injury'] = _df['Neural injury'].astype('category')
    _df['APOE4'] = _df['APOE4'].astype('category')
    _df['DX_3STEP'] = _df['DX_3STEP'].astype('int')
    _df['DX_4STEP'] = _df['DX_4STEP'].astype('int')
    if 'RID' in _df.columns:
        _df['RID'] = _df['RID'].astype('int')
    if 'event' in _df.columns:
        _df['event'] = _df['event'].astype('category')

def get_probe_set(_dir, _class_type, method, p):
    
    filename=  _dir+"/probes_"+_class_type+"_"+method+"_"+str(p)+".txt"
    _list = []
    with open(filename) as f:
        _list = f.read().splitlines()   
    return _list

pd.set_option('future.no_silent_downcasting', True)
def data_filtering_by_classtype(_class_type, _df_original):
    _df = _df_original.copy(deep=True)
    _df = _df[ (_df['event'] == '0') | (_df['event'] == '1')| (_df['event'] == '1_2') ]
    if _class_type == 'cu_mci_ad':
        _df['event'] = _df['event'].replace({'1_2':2})  
        _df['event'] = _df['event'].astype('int')
    elif _class_type == 'cumci_ad':
        _df['event'] = _df['event'].replace({'1':0})
        _df['event'] = _df['event'].replace({'1_2':1})        
        _df['event'] = _df['event'].astype('int')
    elif _class_type == 'cu_mci':     
        _df = _df[ (_df['event'] == '0') | (_df['event'] == '1') ]        
        _df['event'] = _df['event'].astype('int')
    elif _class_type == 'mci_ad':       
        _df = _df[ (_df['event'] == '1') | (_df['event'] == '1_2') ]        
        _df['event'] = _df['event'].replace({'1':0})
        _df['event'] = _df['event'].replace({'1_2':1})
    
    return _df

def build_dataset_by_probes(df_dict, df_rna, _target_class_type, _event_value_method, _filename):
    #filename=  '/disk2/output/mci/gsea/common_probes.txt'
    
    # probe 목록이 주어진 경우
    #conversion_type = 'BPO'
    try:
        rna_features = list(pd.read_csv(_filename,sep='\t')['Probe Set ID'].unique())
    except Exception as e:
        with open(_filename) as f:
            rna_features = f.read().splitlines()
        
    df_sub = df_dict[_event_value_method][['time','event']].merge(df_rna[rna_features], left_index = True, right_index = True)
    
    df_sub = data_filtering_by_classtype(_target_class_type,df_sub)
    
    
    _data_x = df_sub[ [a for a in df_sub.columns if a not in ['event','time']] ]
    _data_y = df_sub['event']
    
    return df_sub, _data_x, _data_y


def build_dataset(_output_dir, df_dict, df_rna, target_class_type, event_value_method, cols_comb, conversion_type, rna_filter_method, rna_filter_pvalue):

    filename=  _output_dir+"/probes/probes_"+conversion_type+"_"+rna_filter_method+"_"+str(rna_filter_pvalue)+".txt"
    with open(filename) as f:
        my.col_type_map[len(my.col_type_map)-1]  = f.read().splitlines()  
    rna_features = my.col_type_map[len(my.col_type_map)-1]
    general_features = []
    for _i in range(len(cols_comb)-1):                    
        if cols_comb[_i]:
            general_features.extend(my.col_type_map[_i])
    
    if cols_comb[len(cols_comb)-1]:
        df_sub = df_dict[event_value_method][['time','event'] + general_features].merge(df_rna[rna_features], left_index = True, right_index = True)
    else:
        df_sub = df_dict[event_value_method][['time','event'] + general_features]
    
    #logging.info( df_dict[event_value_method]['event'].value_counts())
    #logging.info( df_sub['event'].value_counts())
    df_sub = data_filtering_by_classtype(target_class_type,df_sub)
    
    
    _data_x = df_sub[ [a for a in df_sub.columns if a not in ['event','time']] ]
    _data_y = df_sub[['event','time']]
    #logging.info( _data_y.value_counts())
    return df_sub, _data_x, _data_y