# MotifRLGen: ACPs Generation based on Motif-Constrained Reinforcement Learning
This project includes documents for MotifRLGen, a method for generating anticancer peptides against breast cancer and lung adenocarcinoma based on fixed motifs; and BiACPred, a method for predicting anticancer peptides specific to particular cancer types.

![overview](overview.jpg)  

## 🔖 Data Available  
For **BiACPred**, the data is provided in the [./BiACPred/data/](./BiACPred/data/) 
Include sequences for peptides targeting breast cancer and lung adenocarcinoma and negative sequence
For **MotifRLGen**, the data is provided in the [./MotifRLGen/data](./MotifRLGen/data) 
Including motifs derived from peptides against breast cancer and peptides against lung adenocarcinoma

## Python Environment Setup
The required runtime environment configuration file is: [acp_env.yml](./acp_env.yml)  

The relevant environment can be configured using the following command:
```
conda env create -f acp_env.yml
conda activate acp_env
```

## Download ESM2 Model  
The ESM2 model is used in the both tasks.  
Please download the required files.  
👉 Recommended download (config.json, pytorch_model.bin, special_tokens_map.json, tokenizer_config.json, vocab.txt) from the [huggingface](https://huggingface.co/Rocketknight1/esm2_t33_650M_UR50D/tree/main) 
and place the relevant files in their respective subfolders.

## Prediction of Peptides Against Breast Cancer and Lung Adenocarcinoma Using BiACPred
This tool can also be used as other cancer-specific predictor; simply replace the data with the positive and negative sequences you need and the corresponding label files.
The path to the relevant file is specified at the beginning of the Python file. Before running the program, replace the file path with the actual path.
### Use ks_embedding_split.py to split the dataset into a 5-folds training set and test set using the stratified Kennard–Stone (KS) algorithm
```
cd ./BiACPred/
python ks_embedding_split.py
```

### After splitting the dataset, proceed with the prediction
Predictions for peptides targeting breast cancer and lung adenocarcinoma must be conducted separately.
```
python ks_binary_class.py
```

## Generation of Multifunctional Anticancer Peptides Targeting Breast Cancer and Lung Adenocarcinoma
This tool can also be used as other cancer-specific generator; simply replace the motif datas you need and the corresponding label files.
Motifs can be generated using anticancer peptide sequences obtained from the MEME website.
```
python train_multilayout.py
```

