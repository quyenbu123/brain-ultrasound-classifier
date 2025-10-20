#install venv
python -m venv venv
#activate venv
.\venv\Scripts\activate
#install requirements.txt
pip install -r requirements.txt
py -3.12 -m venv venv_gpu
.\venv_gpu\Scripts\Activate.ps1

Crop:
    Run:    python skull_crop.py -i preprocess -o cropped_out --hough
        or  python skull_crop.py -i preprocess -o cropped_out --hough --scale_axes 1.15 --pad_ratio 0.1 
    Suggest value:
        scale_axes: 1.25–1.40
        pad_ratio: 0.10–0.18

Quality:
    Run: python enhance_quality.py -i cropped_out -o enhanced_images

Train_RESNET-50:
    python resnet50.py --data_dir dataset --out_dir runs/resnet50 --epochs 25
    python resnet50.py --data_dir dataset --out_dir runs/resnet50 --epochs 25 --lr_l2 5e-5 --lr_l1 3e-5 --lr_stem 3e-5

    python resnet50.py --data_dir dataset --out_dir runs/resnet50_gpu --epochs 40 --primary_metric pr_auc --weighted_sampler --early_stop_patience 0 --loss focal --focal_gamma 2.0 --focal_alpha 0.5 --norm per_image --amp --workers 4 --batch_size 32

Test: 
    python evaluate_resnet50.py --data_dir dataset --ckpt runs/resnet50/best_model.pt