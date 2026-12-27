"""Synthetic assignment and noise generation from MvMHAT++.

Source: https://github.com/RuizeHan/MvMHAT
MvMHAT++/pretrain_dhn/generate_pretrain_dataset.py
"""
import math
import random

import numpy as np

def generate_gt_label(view_num,total_person_num_min,total_person_num_max,each_view_num_ratio_min,out_num_max,in_num_max):
    # 3-6个视角(TODO 改为3-4个视角），每个视角5-15人
    each_num=[]
    each_id=[]
    # 先生成场景中的总人数
    total_person_num=random.randint(total_person_num_min,total_person_num_max)
    each_view_person_num_min=math.floor(total_person_num*each_view_num_ratio_min)
    # id_list=np.array([(i+1) for i in range(total_person_num)])
    id_list = [(i + 1) for i in range(total_person_num)]
    # 拼接顺序如下：视角1帧1，视角1帧2；视角2帧1，视角2帧2......
    for i in range(view_num):
        # 先生成时刻1时刻的id_list
        time1_viewi_num=random.randint(each_view_person_num_min,total_person_num)
        time1_select_list=id_list.copy()
        random.shuffle(time1_select_list)
        time1_viewi_idlist=time1_select_list[:time1_viewi_num]
        # 生成时刻2的id_list
        time2_select_list=time1_viewi_idlist.copy()
        out_view_num=random.randint(0,min(out_num_max,time1_viewi_num))
        select_in_idlist=list(set(id_list)-set(time1_viewi_idlist))
        random.shuffle(select_in_idlist)
        in_view_num=random.randint(0,min(in_num_max,len(select_in_idlist)))
        random.shuffle(time2_select_list)
        after_out_idlist=time2_select_list[out_view_num:]
        time2_viewi_idlist=after_out_idlist+select_in_idlist[:in_view_num]
        random.shuffle(time2_viewi_idlist)
        each_id.extend(time1_viewi_idlist)
        each_id.extend(time2_viewi_idlist)
        each_num.append(len(time1_viewi_idlist))
        each_num.append(len(time2_viewi_idlist))

    each_id=np.array(each_id)
    GT_matrix = np.float32(each_id.reshape(1,len(each_id)) == each_id.reshape(len(each_id),1))
    return GT_matrix,each_num


def generate_noise_matrix(GT_matrix,each_num,all_zero_noise_ratio,one_noise_min,one_noise_max,diagonal_one_noise_ratio,false_ratio,zero_false_case_max,one_false_case_max):
    # np.split特性，each_num需要是切分的位置；tensor不需要
    sum=0
    each_len=[]
    for i in each_num[:-1]:
        sum+=i
        each_len.append(sum)
    #
    row = np.split(GT_matrix, each_len, axis=0)
    dis_row_col = [list(np.split(i, each_len, axis=1)) for i in row]
    for index_i in range(len(dis_row_col)):
        for index_j in range(len(dis_row_col)):
            one=dis_row_col[index_i][index_j]
            GT=one.copy()
            for i in range(one.shape[0]):
                hang=one[i]
                sum=np.sum(hang)
                # 全0情况
                if sum==0.0:
                    random_case=random.randint(1,100000)
                    # 落入极端情况
                    if random_case <= 100000*false_ratio:
                        index=[i for i in range(len(hang))]
                        random.shuffle(index)
                        max_index=index[0]
                        max=random.uniform(0.4,zero_false_case_max)
                        one[i][max_index]=max
                        left=1.0-max
                        for j in range(1,len(hang)-1):
                            noise=random.uniform(0,left)
                            one[i][index[j]]=noise
                            left-=noise
                        one[i][index[-1]]=left

                    # 没落入极端情况
                    else:
                        one[i]=1.0/(len(hang))
                        index=[i for i in range(len(hang))]
                        random.shuffle(index)
                        neg_num=random.randint(1,len(hang)-1)
                        # 原方法
                        #left=random.uniform(0,all_zero_noise_ratio/len(hang))
                        # left=all_zero_noise_ratio/len(hang)*random.random()
                        # neg_left=-left
                        # 生成正浮动噪声
                        # for j in range(add_num-1):
                        #     noise=left*random.random()
                        #     one[i][index[j]]+=noise
                        #     left-=noise
                        # one[i][index[add_num-1]]+=left
                        # 生成负浮动噪声
                        # for j in range(add_num,len(hang)-1):
                        #     noise=neg_left*random.random()
                        #     one[i][index[j]]+=noise
                        #     neg_left-=noise
                        # one[i][index[len(hang)-1]]+=neg_left
                        # 新方法
                        # 生成负浮动
                        left=0
                        for j in range(neg_num):
                            # noise=all_zero_noise_ratio*random.random()/len(hang)
                            noise = random.uniform(0,all_zero_noise_ratio/len(hang))
                            one[i][index[j]]-=noise
                            left+=noise
                        # 生成正浮动
                        for j in range(neg_num,len(hang)-1):
                            # noise=left*random.random()
                            noise = random.uniform(0,left)
                            one[i][index[j]]+=noise
                            left-=noise
                        one[i][index[-1]]+=left
                # 含1的情况
                else:
                    if index_i==index_j:
                        # left=diagonal_one_noise_ratio*random.random()
                        left = random.uniform(0,diagonal_one_noise_ratio)
                    else:
                        # left=one_noise_ratio*random.random()
                        random_case = random.randint(1, 100000)
                        # 落入极端情况
                        if random_case <= 100000 * false_ratio:
                            left=random.uniform(0.5,one_false_case_max)
                        # 没落入极端情况
                        else:
                            left = random.uniform(one_noise_min,one_noise_max)
                    id=np.argmax(one[i])
                    one[i][id]-=left
                    index=[i for i in range(len(hang)) if i!= id]
                    random.shuffle(index)
                    for j in range(len(index)-1):
                        # noise=left*random.random()
                        noise = random.uniform(0,left)
                        one[i][index[j]]+=noise
                        left-=noise
                    one[i][index[-1]]+=left
            # print('')
    return GT_matrix
