# Prerequisites

**Please ensure you have prepared the environment and the nuScenes dataset.**

# Train and Test

Train FB-OCC with 8 GPUs 
```
./tools/dist_train.sh ./occupancy_configs/fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e.py 8


./tools/dist_train.sh ./occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_ss.py 4

./tools/dist_train.sh ./occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_sat.py 4

./tools/dist_train.sh ./occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_street_fintune.py 2
```

Eval FB-OCC with 8 GPUs
```
./tools/dist_test.sh ./occupancy_configs/fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e.py ./path/to/ckpts.pth 8


./tools/dist_test.sh ./occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_ss.py ./work_dirs/fbocc-r50-cbgs_depth_16f_16x4_20e_ss/iter_54000.pth 1

./tools/dist_test.sh ./occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_street_.py ./work_dirs/fbocc-r50-cbgs_depth_16f_16x4_20e_ss/iter_54000.pth 1
```



```
./tools/dist_train_03.sh occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_ss_scratch.py

/tools/dist_train_47.sh occupancy_configs/ss_fb_occ/fbocc-r50-cbgs_depth_16f_16x4_20e_ss_scratch.py
```