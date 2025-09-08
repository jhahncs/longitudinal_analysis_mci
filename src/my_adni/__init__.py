import logging
import os
from datetime import datetime

output_dir = 'C:/workkspace/longitudinal_analysis_mci/output'
#output_dir = 'd:/output/mci'

cols_demo = ['AGE','PTGENDER','PTEDUCAT','APOE4']
cols_nero = ['MMSE','ADNI_MEM','ADNI_LAN','ADNI_VS','ADNI_EF','ADNI_EF2']
cols_protein = ['UGOTPTAU181','NFL']
cols_fdg = ['FDG_bl','Neural injury']

#value_reduce_methods = ['delta_ratio_bl','delta_ratio_avg','bl','avg']
#value_reduce_methods = ['delta_ratio_bl_norm','delta_ratio_avg_norm','bl_norm','avg_norm','delta_bl','delta_avg','bl','avg']
value_reduce_methods = ['delta_bl','delta_avg','bl','avg','event']

col_type_map = {}
col_type_map[0] = cols_demo
col_type_map[1] = cols_nero
col_type_map[2] = cols_protein
col_type_map[3] = ['Neural injury']
col_type_map[4] = []


data_x_type_list = ["0","1","1_2","all"]

rnd_filter_groups = ['cumci_ad','cu_mci_ad','cu_mci','mci_ad']

if not os.path.exists(output_dir):
    os.mkdir(output_dir)
if not os.path.exists(output_dir+"/logs"):
    os.mkdir(output_dir+"/logs")


cur_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")


# 로그 생성
logger = logging.getLogger()

# 로그의 출력 기준 설정
logger.setLevel(logging.INFO)

# log 출력 형식
formatter = logging.Formatter('%(asctime)s[%(levelname)s]: %(message)s')

while logger.hasHandlers():
    logger.removeHandler(logger.handlers[0])
    
    
# log 출력
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

# log를 파일에 출력
file_handler = logging.FileHandler(output_dir+'/logs/'+cur_time_str+'.log')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

import matplotlib as mpl
import matplotlib.pyplot as plt
 

 
#!apt -qq -y install fonts-nanum
#fm.findSystemFonts(fontpaths=None, fontext='ttf')

import matplotlib.font_manager as fm
#fontpath = '/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf'
fontpath = 'c:/windows/fonts/NanumGothic-Bold.ttf'
font = fm.FontProperties(fname=fontpath, size=9)
plt.rc('font', family='NanumBarunGothic') 
#fm._rebuild()
