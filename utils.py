# Author: Patricia A. Apellániz
# Email: patricia.alonsod@upm.es
# Date: 05/09/2023


# Packages to import
import os
import pickle
import json 
from datasets.ctgan_datasets import *
from datasets.medical_datasets import *
from itertools import product

# Check if file exists
def check_file(path, msg, csv=False):
    if os.path.exists(path):
        if csv:
            return pd.read_csv(path)
        file = open(path, 'rb')
        results = pickle.load(file)
        file.close()
        return results
    else:
        raise FileNotFoundError(msg)


# Save dictionary to pickle file
def save(res, path):
    with open(path, 'wb') as handle:
        pickle.dump(res, handle, protocol=pickle.HIGHEST_PROTOCOL)


# Function that preprocesses the data
def preprocess_data(dataset_name, args):
    if dataset_name == 'adult':
        data = preprocess_adult(dataset_name)
    elif dataset_name == 'metabric':
        data = preprocess_metabric(dataset_name)
    elif dataset_name == 'std':
        data = preprocess_std(dataset_name, args)
    elif dataset_name == 'adult_bin_10':
        data = preprocess_adult_bin(10)
    elif dataset_name == 'adult_bin_15':
        data = preprocess_adult_bin(15)
    elif dataset_name == 'mimic_10':
        data = preprocess_mimic(10)
    elif dataset_name == 'mimic_15':
        data = preprocess_mimic(15)
    else:
        raise RuntimeError('Dataset not recognized')
    return data


# Function that creates output directories for each task
def create_output_dir(task, args):
    for dataset_name in args['datasets']:
        if 'sota' in task:
            for model in args['models']:
                os.makedirs(args['sota_output_dir'] + dataset_name + os.sep + model + os.sep, exist_ok=True)
        else:
            for params in args['param_comb']:
                for seed in range(args['n_seeds']):
                    model_path = str(params['latent_dim']) + '_' + str(
                        params['hidden_size']) + '_' +  str(params['batch_size']) + '_' + str(
                        params['lr'])+ os.sep + 'seed_' + str(seed)
                    os.makedirs(args['output_dir'] + dataset_name + os.sep + 'bgm' + os.sep + model_path + os.sep,
                                exist_ok=True)
                    if args['gauss']:
                        os.makedirs(args['output_dir'] + dataset_name + os.sep + 'gauss' + os.sep + model_path + os.sep,
                                    exist_ok=True)


# Function that sets environment configuration
def run_args():
    args = {}

    # Data
    datasets = []
    dataset_name = 'mimic_15'
    if dataset_name == 'all':
        datasets = ['adult', 'metabric', 'std', 'adult_bin_10', 'adult_bin_15', 'mimic_10', 'mimic_15']
    else:
        datasets.append(dataset_name)
    args['datasets'] = datasets
    print('[INFO] Datasets: ', datasets)

    # Path
    args['abs_path'] = os.path.dirname(os.path.abspath(__file__)) + os.sep

    # Missing data related parameters
    # Additional parameters related to model architecture
    args['model_mask'] = False  # Use missing info mask during training

    # Depending on the task, set the arguments
    args['input_dir'] = args['abs_path'] + 'datasets' + os.sep + 'raw_data' + os.sep

    # Training and testing configurations for savae and sota models
    args['train'] = True
    args['eval'] = True
    args['early_stop'] = True
    args['n_epochs'] = 200

    # Gaussian generation to compare with TVAE
    args['gauss'] = False

    # VAE hyperparameters
    args['n_threads'] = 5
    args['n_seeds'] = 5

    lr_range = [1e-2, 1e-3, 1e-4]
    batch_size_range = [500, 1000]
    hidden_size_range = [50, 100, 150]
    latent_dim_range = [2, 5, 10, 20]
    names = ['hidden_size', 'latent_dim', 'batch_size', 'lr']

    param_combos = product(hidden_size_range, latent_dim_range, batch_size_range, lr_range)
    param_combos = [dict(zip(names,i)) for i in param_combos]
    
    param_path = '/home/caitlin/Documents/Tabular_GAN/vae-bgm_data_generator/missed_mimic_15_params.json'
    with open(param_path) as f:
        param_combos = json.load(f)

    param_combos = [{key: float(value) for key, value in i.items()} for i in param_combos]
    param_combos = param_combos

    if param_combos[0]['hidden_size'] == 100:
        param_combos[0]['hidden_size'] = 65
    if param_combos[0]['hidden_size'] == 150:
        param_combos[0]['hidden_size'] = 675


 


    args['param_comb'] = param_combos

    # Generation parameters
    args['classifiers_list'] = ['RF']

    # Dataset nature (for validation)
    args['sa_datasets'] = ['metabric', 'std']
    args['cl_datasets'] = ['adult','adult_bin_10', 'adult_bin_15', 'mimic_10', 'mimic_15']

    # SOTA models
    args['sota_output_dir'] = args['abs_path'] + 'data_generation' + os.sep + 'output_sota' + os.sep
    model_name = 'ctgan'
    args['models'] = ['ctgan'] if model_name == 'all' else [model_name]

    # VAE
    args['train_vae'] = True
    args['output_dir'] = args['abs_path'] + 'data_generation' + os.sep + 'output_generator' + os.sep

    return args
