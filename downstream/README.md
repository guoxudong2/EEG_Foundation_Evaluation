# EEGPT: Pretrained Transformer for Universal and Reliable Representation of EEG Signals

This repository is the implementation of EEG foundation models evaluation on seizure prediction task.
![image](figures/architecture.png)

## Requirements

To install requirements:

```bash
pip install -r requirements.txt
```


## Datasets

Download the official CHBMIT Dataset at: https://physionet.org/content/chbmit/1.0.0/
place the downloaded file at: ./datasets/downstream/CHB_MIT_Scalp_EEG
```bash
cd ./datasets/downstream/CHB_MIT_Scalp_EEG
python prepare_chbmit.py
```
## Pretrained Models

You can download pretrained models here:

- [EEG_large](https://figshare.com/s/e37df4f8a907a866df4b) (in the 'Files/EEGPT/checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt') trained on mixed dataset (58-channels, 256Hz, 4s time length EEG) using patch size 64. 

For downstream tasks, you should place it into `checkpoint` folder as file name "checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt". To use the model, simply load the checkpoint and pass it to the `EEGPTClassifier` class in "downstream/Modules/models/EEGPT_mcae_finetune.py".

Other pretrained models:

- [BENDR](https://github.com/SPOClab-ca/BENDR) should be placed into `downstream/Modules/models/encoder.pt`.
- [BIOT](https://github.com/ycq091044/BIOT/tree/main/pretrained-models) should be placed into `downstream/Modules/BIOT/EEG-PREST-16-channels.ckpt`,`downstream/Modules/BIOT/EEG-SHHS+PREST-18-channels.ckpt`,`downstream/Modules/BIOT/EEG-six-datasets-18-channels.ckpt`.
- [LaBraM](https://github.com/935963004/LaBraM) should be placed into `downstream/Modules/LaBraM/labram-base.pth`.

## PRETRAINING TASK

To pretrain the model(s) in the paper, configure the `pretrain/configs.py` and run this command:

```bash
cd pretrain
python run_pretraining.py
```

## DOWNSTREAM TASK : CHBMIT

run this command:

```bash
cd downstream
python train_and_evaluate_foundation_chbmit.py
```
